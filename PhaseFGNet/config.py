from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    dataset: str = 'PEMS08'
    horizon: int = 288
    max_epochs: int = 100
    min_epochs: int = 30
    seed: int = 2026
    history: int = 4320
    period: int = 288
    dim: int = 8
    routers: int = 8
    temporal_heads: int = 4
    semantic_heads: int = 4
    semantic_topk: int = 4
    prototype_windows: int = 64
    ffn_hidden: int = 32
    window: int = 24
    max_lag: int = 12
    reference_end: int = 5760
    train_start: int = 5760
    eligibility: int = 576
    train_stride: int = 12
    selection_stride: int = 12
    batch_size: int = 8
    eval_batch_size: int = 16
    learning_rate: float = .001
    weight_decay: float = .0001
    grad_clip: float = 5.
    role_aux: float = 0.
    dropout: float = 0.
    edge_chunk: int = 128
    recent_length: int = 0
    train_target_min: float | None = None
    final_validation_stride: int = 1

    @property
    def recent(self):
        return self.recent_length or (24 if self.horizon == 12 else self.horizon)

    def dictionary(self):
        return dict(asdict(self), recent=self.recent, revin_variance='population ddof=0',
                    revin_epsilon=1e-5, revin_affine=False, ref_mode='prefix20',
                    semantic_projection_bias=False, temporal_projection_bias=True,
                    initialization='PyTorch Linear/MHA defaults; anchors normal std=1/sqrt(8); TOD and I3 zero',
                    implementation='PhaseFormer I123')
