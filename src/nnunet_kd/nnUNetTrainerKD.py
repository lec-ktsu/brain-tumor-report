"""nnU-Net v2 の学習クラスを拡張した、セグメンテーションの知識蒸留

教師 (学習済みの nnU-Net) を固定して読み込み、生徒 (チャネル数を減らした nnU-Net) の学習損失に蒸留の項を足す。
出力は領域 (WT / TC / ET) ごとの sigmoid (region-based training) を前提とする。

蒸留の方式は環境変数 KD_MODE で選ぶ:
  none        : (a) 生徒の単独学習 (正解ラベルだけ)
  kd          : (b) Hinton 型の出力の蒸留。領域ごとの 2 値の KL を温度 T で計算し T^2 を掛ける
                    (Hinton et al. 2015 は softmax のクロスエントロピーで定式化。sigmoid の 2 値への拡張は本実装の選択)
  cwd         : (c) Channel-wise Distillation (Shu et al. ICCV 2021)。チャネルごとに空間方向の softmax (温度 T) を取り、
                    KL(教師 || 生徒) に T^2 を掛けてチャネルとバッチで平均する
  kd_fitnet   : (d) (b) に FitNets 型 (Romero et al. ICLR 2015) の特徴の蒸留を加える。
                    生徒のエンコーダの段の出力を 1x1x1 畳み込みで教師のチャネル数に写し、教師の特徴との MSE を取る

その他の環境変数:
  KD_TEACHER_DIR : 教師の学習結果のフォルダ (…/Dataset001_BrainTumour/<trainer>__<plans>__3d_fullres)
  KD_TEACHER_FOLD (既定 0), KD_TEACHER_CKPT (既定 checkpoint_final.pth)
  KD_T (温度。既定: kd は 2、cwd は 4)
  KD_W (出力の蒸留の重み。既定: kd は 1、cwd は 3 (CWD 論文のロジットに対する値))
  KD_FEAT_W (特徴の蒸留の重み。既定 1), KD_FEAT_STAGE (特徴を取るエンコーダの段。既定 3 = 1/8 解像度)
  KD_EPOCHS (エポック数。既定 250)
"""
import os

import numpy as np

import torch
import torch.nn.functional as F
from torch import nn, autocast

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
from batchgenerators.utilities.file_and_folder_operations import load_json, join


def _unwrap(net):
    """torch.compile や DDP の包みを外した本体を返す"""
    net = getattr(net, "module", net)
    return getattr(net, "_orig_mod", net)


def binary_kd_loss(s_logit, t_logit, T):
    """領域ごとの 2 値の KL (= 教師の確率を目標とする BCE から教師のエントロピーを引いたもの) × T^2。全要素で平均"""
    p_t = torch.sigmoid(t_logit / T)
    bce = F.binary_cross_entropy_with_logits(s_logit / T, p_t, reduction="none")
    # 教師のエントロピー (定数) を引いて KL にする。勾配は BCE と同じだが、損失の値が 0 に近づくので監視しやすい
    eps = 1e-6
    ent = -(p_t * torch.log(p_t.clamp_min(eps)) + (1 - p_t) * torch.log((1 - p_t).clamp_min(eps)))
    return (bce - ent).mean() * T * T


def cwd_loss(s_logit, t_logit, T):
    """Channel-wise Distillation: チャネルごとに空間方向の softmax を取り、KL(教師 || 生徒) × T^2。チャネル・バッチで平均"""
    b, c = s_logit.shape[:2]
    s = s_logit.reshape(b, c, -1) / T
    t = t_logit.reshape(b, c, -1) / T
    p_t = F.softmax(t, dim=-1)
    kl = (p_t * (F.log_softmax(t, dim=-1) - F.log_softmax(s, dim=-1))).sum(-1)  # (b, c)
    return kl.mean() * T * T


class nnUNetTrainerKD(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("KD_EPOCHS", 250))
        self.kd_mode = os.environ.get("KD_MODE", "none")
        assert self.kd_mode in ("none", "kd", "cwd", "kd_fitnet"), self.kd_mode
        default_T = 4.0 if self.kd_mode == "cwd" else 2.0
        default_W = 3.0 if self.kd_mode == "cwd" else 1.0
        self.kd_T = float(os.environ.get("KD_T", default_T))
        self.kd_w = float(os.environ.get("KD_W", default_W))
        self.feat_w = float(os.environ.get("KD_FEAT_W", 1.0))
        self.feat_stage = int(os.environ.get("KD_FEAT_STAGE", 3))
        self.teacher = None
        self.adapter = None
        self._feats = {}

    # ---- 教師の読み込み ----
    def _load_teacher(self):
        tdir = os.environ["KD_TEACHER_DIR"]
        fold = os.environ.get("KD_TEACHER_FOLD", "0")
        ckpt_name = os.environ.get("KD_TEACHER_CKPT", "checkpoint_final.pth")
        t_plans = PlansManager(load_json(join(tdir, "plans.json")))
        t_dataset_json = load_json(join(tdir, "dataset.json"))
        t_conf = t_plans.get_configuration(self.configuration_name)
        n_in = determine_num_input_channels(t_plans, t_conf, t_dataset_json)
        n_out = t_plans.get_label_manager(t_dataset_json).num_segmentation_heads
        teacher = get_network_from_plans(t_conf.network_arch_class_name, t_conf.network_arch_init_kwargs,
                                         t_conf.network_arch_init_kwargs_req_import, n_in, n_out,
                                         allow_init=True, deep_supervision=False)
        ckpt = torch.load(join(tdir, f"fold_{fold}", ckpt_name), map_location="cpu", weights_only=False)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["network_weights"].items()}
        teacher.load_state_dict(sd)
        teacher.to(self.device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self.print_to_log_file(f"KD: teacher loaded from {tdir} fold {fold} ({ckpt_name}), "
                               f"params {sum(p.numel() for p in teacher.parameters()):,}")
        return teacher

    def _hook(self, name):
        def fn(_m, _i, out):
            self._feats[name] = out
        return fn

    def initialize(self):
        super().initialize()
        self.print_to_log_file(f"KD: mode={self.kd_mode} T={self.kd_T} w={self.kd_w} "
                               f"feat_w={self.feat_w} feat_stage={self.feat_stage} epochs={self.num_epochs}")
        self.print_to_log_file(f"KD: student params {sum(p.numel() for p in self.network.parameters()):,}")
        if self.kd_mode == "none":
            return
        self.teacher = self._load_teacher()
        if self.kd_mode == "kd_fitnet":
            s_stage = _unwrap(self.network).encoder.stages[self.feat_stage]
            t_stage = self.teacher.encoder.stages[self.feat_stage]
            s_stage.register_forward_hook(self._hook("s"))
            t_stage.register_forward_hook(self._hook("t"))
            s_ch = _unwrap(self.network).encoder.output_channels[self.feat_stage]
            t_ch = self.teacher.encoder.output_channels[self.feat_stage]
            self.adapter = nn.Conv3d(s_ch, t_ch, kernel_size=1).to(self.device)
            self.print_to_log_file(f"KD: FitNets adapter {s_ch} -> {t_ch} at encoder stage {self.feat_stage}")
            # 射影層も学習するので、最適化の対象に含めて作り直す
            self.optimizer, self.lr_scheduler = self.configure_optimizers()

    def configure_optimizers(self):
        params = list(self.network.parameters())
        if self.adapter is not None:
            params += list(self.adapter.parameters())
        optimizer = torch.optim.SGD(params, self.initial_lr, weight_decay=self.weight_decay,
                                    momentum=0.99, nesterov=True)
        from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
        return optimizer, PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)

    # ---- 学習の 1 ステップ (nnUNetTrainer.train_step に蒸留の項を加えたもの) ----
    def train_step(self, batch: dict) -> dict:
        if self.kd_mode == "none":
            return super().train_step(batch)
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        target = [i.to(self.device, non_blocking=True) for i in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        ctx = autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context()
        with ctx:
            with torch.no_grad():
                t_out = self.teacher(data)
            output = self.network(data)
            l_seg = self.loss(output, target)
            s_out = output[0] if isinstance(output, (list, tuple)) else output  # 最も解像度の高い出力
            s32, t32 = s_out.float(), t_out.float()
            if self.kd_mode == "cwd":
                l_kd = cwd_loss(s32, t32, self.kd_T)
            else:
                l_kd = binary_kd_loss(s32, t32, self.kd_T)
            l = l_seg + self.kd_w * l_kd
            l_feat = torch.zeros((), device=self.device)
            if self.kd_mode == "kd_fitnet":
                l_feat = F.mse_loss(self.adapter(self._feats["s"]).float(), self._feats["t"].float().detach())
                l = l + self.feat_w * l_feat

        params = list(self.network.parameters()) + (list(self.adapter.parameters()) if self.adapter is not None else [])
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(params, 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(params, 12)
            self.optimizer.step()
        return {"loss": l.detach().cpu().numpy(), "loss_seg": l_seg.detach().cpu().numpy(),
                "loss_kd": l_kd.detach().cpu().numpy(), "loss_feat": l_feat.detach().cpu().numpy()}

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        if self.kd_mode != "none" and train_outputs:
            import numpy as np
            m = {k: float(np.mean([o[k] for o in train_outputs])) for k in ("loss_seg", "loss_kd", "loss_feat")}
            self.print_to_log_file(f"KD: loss_seg {m['loss_seg']:.4f}  loss_kd {m['loss_kd']:.4f}  "
                                   f"loss_feat {m['loss_feat']:.4f}")


class nnUNetTrainerKDDiag(nnUNetTrainerKD):
    """CWD の発散の原因を調べるための学習クラス (nnUNetTrainerKD と同じ学習に、診断の記録と対策の切り替えを加えたもの)

    エポックごとに次をログに書く:
      - 重みのノルム (畳み込みの重みだけ、全体) と最大値
      - 生徒の畳み込みの出力の最大絶対値 (エポック内の最大。半精度の上限は 65504) と、無限大を含んだ反復の数
      - 勾配のノルム (GradScaler で元の大きさに戻した後、打ち切りの前) の中央値と最大値、打ち切られた反復の割合
      - 勾配があふれて更新を飛ばした反復の数と、GradScaler のスケール
      - 各エポックの最初の反復での、セグメンテーションの損失と蒸留の項それぞれの勾配のノルム
    対策の切り替え (環境変数):
      KD_AMP      : fp16 (既定、nnU-Net と同じ) / bf16 / fp32 (autocast なし)
      KD_WD       : 重み減衰 (既定は nnU-Net の 3e-5)
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.amp = os.environ.get("KD_AMP", "fp16")
        assert self.amp in ("fp16", "bf16", "fp32"), self.amp
        if "KD_WD" in os.environ:
            self.weight_decay = float(os.environ["KD_WD"])
        self._act_max, self._act_inf = 0.0, 0
        self._diag = []
        self._first_iter = True

    def initialize(self):
        super().initialize()
        if self.amp != "fp16":
            self.grad_scaler = None   # bf16 と fp32 では GradScaler は不要
        for m in _unwrap(self.network).modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                m.register_forward_hook(self._act_hook)
        self.print_to_log_file(f"DIAG: amp={self.amp} weight_decay={self.weight_decay}")

    def load_checkpoint(self, filename_or_checkpoint):
        super().load_checkpoint(filename_or_checkpoint)
        for g in self.optimizer.param_groups:   # 最適化器の状態を読み込むと重み減衰も戻るので、設定し直す
            g["weight_decay"] = self.weight_decay
        self.print_to_log_file(f"DIAG: resumed at epoch {self.current_epoch}, weight_decay={self.weight_decay}, "
                               f"grad_scaler={'on, scale %g' % self.grad_scaler.get_scale() if self.grad_scaler else 'off'}")

    def _act_hook(self, _m, _i, out):
        if not self.network.training:
            return
        a = out.detach().abs().amax()
        if not torch.isfinite(a):
            self._act_inf_iter = True
        else:
            self._act_max = max(self._act_max, float(a))

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self._act_max, self._act_inf, self._diag, self._first_iter = 0.0, 0, [], True

    def _ctx(self):
        if self.device.type != "cuda" or self.amp == "fp32":
            return dummy_context()
        return autocast(self.device.type, enabled=True, dtype=torch.bfloat16 if self.amp == "bf16" else torch.float16)

    def _losses(self, data, target):
        with torch.no_grad():
            t_out = self.teacher(data)
        output = self.network(data)
        l_seg = self.loss(output, target)
        s_out = output[0] if isinstance(output, (list, tuple)) else output
        s32, t32 = s_out.float(), t_out.float()
        l_kd = cwd_loss(s32, t32, self.kd_T) if self.kd_mode == "cwd" else binary_kd_loss(s32, t32, self.kd_T)
        return l_seg, self.kd_w * l_kd

    def train_step(self, batch: dict) -> dict:
        assert self.kd_mode in ("kd", "cwd"), "診断は出力の蒸留 (kd, cwd) だけに対応"
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        target = [i.to(self.device, non_blocking=True) for i in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        params = [p for p in self.network.parameters() if p.requires_grad]
        self._act_inf_iter = False

        if self._first_iter:   # 損失の項ごとの勾配のノルム (単精度で、更新はしない)
            self._first_iter = False
            with dummy_context():
                l_seg, l_kd = self._losses(data, target)
                g = [torch.autograd.grad(l, params, retain_graph=True, allow_unused=True) for l in (l_seg, l_kd)]
            n = [float(torch.sqrt(sum((x.float() ** 2).sum() for x in gi if x is not None))) for gi in g]
            self.print_to_log_file(f"DIAG: grad norm (fp32, 1st iter) seg {n[0]:.3f}  kd(×w) {n[1]:.3f}")
            del g, l_seg, l_kd

        self.optimizer.zero_grad(set_to_none=True)
        with self._ctx():
            l_seg, l_kd = self._losses(data, target)
            l = l_seg + l_kd
        skipped = False
        if self.grad_scaler is not None:
            scale_before = self.grad_scaler.get_scale()
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            gn = torch.nn.utils.clip_grad_norm_(params, 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
            skipped = self.grad_scaler.get_scale() < scale_before
        else:
            l.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 12)
            if torch.isfinite(gn):
                self.optimizer.step()
            else:
                skipped = True
        self._act_inf += int(self._act_inf_iter)
        self._diag.append((float(gn), skipped))
        return {"loss": l.detach().cpu().numpy(), "loss_seg": l_seg.detach().cpu().numpy(),
                "loss_kd": (l_kd / self.kd_w).detach().cpu().numpy(), "loss_feat": np.float32(0.0)}

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        net = _unwrap(self.network)
        conv_w = [m.weight for m in net.modules() if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d))]
        wn_conv = float(torch.sqrt(sum((w.detach().float() ** 2).sum() for w in conv_w)))
        allp = [p.detach().float() for p in net.parameters()]
        wn = float(torch.sqrt(sum((p ** 2).sum() for p in allp)))
        wmax = float(max(p.abs().max() for p in allp))
        gns = np.array([d[0] for d in self._diag])
        fin = gns[np.isfinite(gns)]
        scale = self.grad_scaler.get_scale() if self.grad_scaler is not None else float("nan")
        self.print_to_log_file(
            f"DIAG: |W| conv {wn_conv:.1f} all {wn:.1f} max {wmax:.2f} | act max {self._act_max:.0f} inf_iters {self._act_inf} | "
            f"grad norm median {np.median(fin) if fin.size else float('nan'):.2f} max {fin.max() if fin.size else float('nan'):.1f} "
            f"clipped {np.mean(fin > 12) if fin.size else float('nan'):.2f} | skipped {sum(d[1] for d in self._diag)} scale {scale:g}")


class nnUNetTrainer_Teacher(nnUNetTrainer):
    """教師の学習用。エポック数を環境変数 TEACHER_EPOCHS で指定する (既定 1000 = nnU-Net の標準)"""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("TEACHER_EPOCHS", 1000))
