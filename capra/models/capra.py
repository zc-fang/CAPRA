from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from utils import (
    apply_sparse_residual_guard,
    TorchInitializationContext,
    stable_int_from_text,
)


# CAPRA models single- and double-gene perturbations with a fixed two-slot
# representation.  Single perturbations use slot 0; the second slot is zeroed.
NUM_PERTURBATION_SLOTS = 2
class OverflowSafeLayerNorm(nn.LayerNorm):
    def forward(self, value):
        # The cutoff is a numerical range guard, not a bound on the response.
        # Both branches evaluate the same affine LayerNorm with the same epsilon.
        risk = value.detach().abs().amax(dim=-1, keepdim=True) > 1e17
        ordinary_input = torch.where(risk, torch.zeros_like(value), value)
        ordinary = F.layer_norm(ordinary_input, self.normalized_shape, self.weight, self.bias, self.eps)
        with torch.autocast(device_type=value.device.type, enabled=False):
            large_input = torch.where(risk, value, torch.zeros_like(value)).double()
            large = F.layer_norm(large_input, self.normalized_shape,
                self.weight.double(), self.bias.double(), self.eps)
        return torch.where(risk, large.to(ordinary.dtype), ordinary)


class GeneAwareResidualDecoder(nn.Module):
    """Decode residuals with expression-gene GenePT features as fixed targets."""

    def __init__(
        self,
        *,
        latent_dim: int,
        embedding_dim: int,
        num_genes: int,
        dropout: float,
        target_gene_embeddings: torch.Tensor,
        init: TorchInitializationContext,
    ) -> None:
        super().__init__()
        min_decoder_dim = 32
        max_decoder_dim = 128
        decoder_dim = max(min_decoder_dim, min(max_decoder_dim, int(latent_dim)))
        target_gene_embeddings = torch.as_tensor(target_gene_embeddings, dtype=torch.float32)
        expected_shape = (int(num_genes), int(embedding_dim))
        if target_gene_embeddings.shape != expected_shape:
            raise ValueError(f"target_gene_embeddings must have shape {expected_shape}")

        target_gene_mask = target_gene_embeddings.abs().sum(dim=1, keepdim=True) > 0.0
        self.target_scale = 1.0 / math.sqrt(float(decoder_dim))
        self.normalize_eps = 1e-8
        self.register_buffer("target_gene_embeddings", target_gene_embeddings.contiguous())
        self.register_buffer("target_gene_mask", target_gene_mask.contiguous())
        self.latent_context = nn.Sequential(
            OverflowSafeLayerNorm(latent_dim),
            init.linear(
                latent_dim,
                latent_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            init.linear_without_global_rng(
                latent_dim,
                decoder_dim,
            ),
        )
        self.target_encoder = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            init.linear(
                embedding_dim,
                decoder_dim,
            ),
            nn.GELU(),
            init.linear(
                decoder_dim,
                decoder_dim,
            ),
        )
        init.zero_init_final_linear(self.latent_context)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        context = self.latent_context(latent)
        target = self.target_encoder(self.target_gene_embeddings)
        normalize_eps = max(self.normalize_eps, torch.finfo(target.dtype).tiny)
        target = F.normalize(target, p=2, dim=1, eps=normalize_eps) * self.target_gene_mask
        return torch.matmul(context, target.transpose(0, 1)) * self.target_scale


class CAPRAModel(nn.Module):
    """Control-anchored perturbation response operator.

    The model receives a sampled control context, per-slot perturbation gene
    embeddings, single-gene prior deltas, and condition-level reliability
    features. It predicts expression as a control-relative anchor plus learned
    additive and pair residuals. The architecture is intentionally shared
    across datasets and contains no dataset-specific routing.
    """

    def __init__(
        self,
        *,
        num_genes: int,
        embedding_dim: int,
        latent_dim: int,
        gene_hidden_dim: int,
        prior_hidden_dim: int,
        operator_hidden_dim: int,
        operator_rank: int,
        feature_dim: int,
        single_stat_dim: int,
        dropout: float,
        target_gene_embeddings: torch.Tensor,
        initialization_seed: int,
    ) -> None:
        """Initialize CAPRA's encoders, low-rank operator head, and decoders.

        Parameters define dimensionality only; all biological or dataset state
        enters through tensors supplied to `forward`. `initialization_seed` is
        only a local parameter-initialization seed and is never used for data
        splitting, sampling, or external evaluation selection.
        """
        super().__init__()
        initial_composition_gain = 1.0
        initial_residual_gate_logit = -2.0
        additive_residual_output_scale = 1.0
        pair_residual_output_scale = 0.25
        initialization_seed = int(initialization_seed)
        init = TorchInitializationContext(initialization_seed)

        self.latent_dim = int(latent_dim)
        self.operator_rank = min(int(operator_rank), int(latent_dim))
        self.additive_residual_output_scale = additive_residual_output_scale
        self.pair_residual_output_scale = pair_residual_output_scale
        # Global composition gain is shared across all datasets and perturbations.
        # It only rescales the universal interaction term; it does not introduce
        # any dataset- or condition-specific behavior.
        self.composition_gain_raw = nn.Parameter(
            torch.tensor(math.log(math.expm1(initial_composition_gain)), dtype=torch.float32)
        )
        # Shared residual gains keep the model anchored to the empirical single-prior
        # baseline at initialization and across all datasets.
        self.single_residual_gain_raw = nn.Parameter(torch.tensor(initial_residual_gate_logit, dtype=torch.float32))
        self.pair_residual_gain_raw = nn.Parameter(torch.tensor(initial_residual_gate_logit, dtype=torch.float32))

        self.control_encoder = nn.Sequential(
            nn.LayerNorm(num_genes * 2),
            init.linear(
                num_genes * 2,
                latent_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            init.linear(
                latent_dim,
                latent_dim,
            ),
        )
        self.prior_delta_encoder = nn.Sequential(
            nn.LayerNorm(num_genes),
            init.linear(
                num_genes,
                prior_hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            init.linear(
                prior_hidden_dim,
                prior_hidden_dim,
            ),
            nn.GELU(),
        )
        self.gene_encoder = nn.Sequential(
            init.linear(
                embedding_dim + prior_hidden_dim + single_stat_dim + feature_dim + 1,
                gene_hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            init.linear(
                gene_hidden_dim,
                gene_hidden_dim,
            ),
            nn.GELU(),
        )

        self.operator_head = nn.Sequential(
            init.linear(
                gene_hidden_dim,
                operator_hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            init.response_head(operator_hidden_dim, latent_dim, self.operator_rank, initialization_seed),
        )
        self.additive_residual_decoder = GeneAwareResidualDecoder(
            latent_dim=latent_dim,
            embedding_dim=embedding_dim,
            num_genes=num_genes,
            dropout=dropout,
            target_gene_embeddings=target_gene_embeddings,
            init=init,
        )
        self.pair_residual_decoder = GeneAwareResidualDecoder(
            latent_dim=latent_dim,
            embedding_dim=embedding_dim,
            num_genes=num_genes,
            dropout=dropout,
            target_gene_embeddings=target_gene_embeddings,
            init=init,
        )
        self.shared_u_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        self.shared_v_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        for tag in ['u', 'v']:
            generator = torch.Generator().manual_seed(stable_int_from_text(f'R11-SD-init|{initialization_seed}|basis_{tag}'))
            initial = torch.randn(latent_dim, latent_dim, dtype=torch.float64, generator=generator)
            q, r = torch.linalg.qr(initial, mode='reduced')
            sign = torch.where(r.diagonal() < 0, -torch.ones(latent_dim, dtype=q.dtype), torch.ones(latent_dim, dtype=q.dtype))
            self.register_buffer(f'shared_{tag}_initial', (q*sign).float()[:, :self.operator_rank].contiguous())


    def _split_operator_params(self, params, bases=None):
        """Decode condition coefficients on the shared orthogonal response bases."""
        u, v = self.operator_bases() if bases is None else bases
        size, slots = params.shape[:2]
        return (u[None, None].expand(size, slots, -1, -1),
                v[None, None].expand(size, slots, -1, -1),
                params[..., :self.operator_rank], params[..., self.operator_rank:])

    @staticmethod
    def _apply_single_operator(
        vector: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        singular: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one low-rank operator to one latent vector per batch item."""
        with torch.autocast(device_type=vector.device.type, enabled=False):
            projected = torch.einsum("bl,blr->br", vector.float(), v.float())
            projected = projected * singular.float()
            return torch.einsum("br,blr->bl", projected, u.float())

    def _apply_slot_operators(
        self,
        base: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        singular: torch.Tensor,
    ) -> torch.Tensor:
        """Apply both perturbation-slot operators to the control latent state."""
        with torch.autocast(device_type=base.device.type, enabled=False):
            projected = torch.einsum("bl,bslr->bsr", base.float(), v.float())
            projected = projected * singular.float()
            return torch.einsum("bsr,bslr->bsl", projected, u.float())


    def forward(
        self,
        *,
        control_mean: torch.Tensor,
        control_std: torch.Tensor,
        single_prior_deltas: torch.Tensor,
        single_prior_stats: torch.Tensor,
        gene_embeddings: torch.Tensor,
        gene_mask: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict the control-relative mean and detached distribution features."""
        batch_size = control_mean.shape[0]
        gene_mask = gene_mask.to(dtype=gene_embeddings.dtype)
        control_input = torch.cat([control_mean, control_std], dim=1)
        gene_mask_3d = gene_mask.unsqueeze(-1)
        expanded_features = features.unsqueeze(1).expand(-1, NUM_PERTURBATION_SLOTS, -1)
        prior_latents = self.prior_delta_encoder(
            single_prior_deltas.reshape(batch_size * NUM_PERTURBATION_SLOTS, -1)
        ).reshape(batch_size, NUM_PERTURBATION_SLOTS, -1)
        gene_inputs = torch.cat(
            [gene_embeddings, prior_latents, single_prior_stats, expanded_features, gene_mask_3d],
            dim=-1,
        )
        gene_latents = self.gene_encoder(gene_inputs)
        z0 = self.control_encoder(control_input)

        operator_params = self.operator_head(gene_latents.reshape(batch_size * NUM_PERTURBATION_SLOTS, -1))
        operator_params = operator_params.reshape(batch_size, NUM_PERTURBATION_SLOTS, -1)
        u, v, singular, bias = self._split_operator_params(operator_params)

        slot_linear = self._apply_slot_operators(z0, u, v, singular) * gene_mask_3d
        slot_bias = bias * gene_mask_3d
        slot_shift = slot_linear + slot_bias
        additive_shift = slot_shift.sum(dim=1)
        anchor_delta = (single_prior_deltas * gene_mask_3d).sum(dim=1)

        double_mask = (gene_mask[:, :1] * gene_mask[:, 1:2]).to(dtype=slot_linear.dtype)
        slot_interaction_ab = self._apply_single_operator(slot_shift[:, 1], u[:, 0], v[:, 0], singular[:, 0]) * double_mask
        slot_interaction_ba = self._apply_single_operator(slot_shift[:, 0], u[:, 1], v[:, 1], singular[:, 1]) * double_mask
        composition_shift = 0.5 * (slot_interaction_ab + slot_interaction_ba)
        composition_scale = F.softplus(self.composition_gain_raw)
        pair_shift = composition_scale * composition_shift

        single_residual_gain = torch.sigmoid(self.single_residual_gain_raw)
        pair_residual_gain = torch.sigmoid(self.pair_residual_gain_raw)
        additive_residual = self.additive_residual_decoder(additive_shift)
        pair_residual = double_mask * self.pair_residual_decoder(pair_shift)
        additive_residual = additive_residual * self.additive_residual_output_scale
        pair_residual = pair_residual * self.pair_residual_output_scale
        additive_residual, pair_residual = apply_sparse_residual_guard(
            additive_residual=additive_residual,
            pair_residual=pair_residual,
            control_mean=control_mean,
            anchor_delta=anchor_delta,
            is_training=self.training,
        )

        prediction = (
            control_mean
            + anchor_delta
            + single_residual_gain * additive_residual
            + pair_residual_gain * pair_residual
        )

        pooled = (gene_latents * gene_mask_3d).sum(1) / gene_mask.sum(1, keepdim=True).clamp_min(1.)
        return prediction, {'shape_features': torch.cat([pooled, z0], 1).detach(),
                            'operator_bases': (u[0, 0].detach(), v[0, 0].detach())}


    def operator_bases(self):
        """Cayley rotations preserve orthogonal shared response coordinates."""
        bases = []
        for raw, initial in [(self.shared_u_raw, self.shared_u_initial),
                             (self.shared_v_raw, self.shared_v_initial)]:
            with torch.autocast(device_type=raw.device.type, enabled=False):
                skew = .5 * (raw.float() - raw.float().T)
                eye = torch.eye(raw.shape[0], device=raw.device)
                value, info = torch.linalg.solve_ex(eye-skew, initial+skew@initial, check_errors=False)
                bases.append(torch.where(info.eq(0), value, torch.full_like(value, float('nan'))))
        return bases

    @torch.no_grad()
    def prepare_condition(self, batch, bases=None):
        """Prepare only condition-constant tensors for this step or prediction call."""
        mask = batch['gene_mask']
        size = len(mask)
        prior = self.prior_delta_encoder(batch['single_prior_deltas'].reshape(size*2, -1)).reshape(size, 2, -1)
        features = batch['features'].unsqueeze(1).expand(-1, 2, -1)
        inputs = torch.cat([batch['gene_embeddings'], prior, batch['single_prior_stats'], features, mask.unsqueeze(-1)], -1)
        latent = self.gene_encoder(inputs)
        params = self.operator_head(latent.reshape(size*2, -1)).reshape(size, 2, -1)
        u, v, singular, bias = self._split_operator_params(params, bases)
        target_bases = []
        for decoder in [self.additive_residual_decoder, self.pair_residual_decoder]:
            target = decoder.target_encoder(decoder.target_gene_embeddings)
            eps = max(decoder.normalize_eps, torch.finfo(target.dtype).tiny)
            target_bases.append(F.normalize(target, p=2, dim=1, eps=eps)*decoder.target_gene_mask)
        return dict(u=u, v=v, singular=singular, bias=bias, mask3=mask.unsqueeze(-1),
                    double=mask[:, :1]*mask[:, 1:2], targets=target_bases,
                    anchor=(batch['single_prior_deltas']*mask.unsqueeze(-1)).sum(1),
                    features=(latent*mask.unsqueeze(-1)).sum(1)/mask.sum(1, keepdim=True).clamp_min(1.))

    @torch.no_grad()
    def infer_contexts(self, control, std, prepared, ids):
        """Reuse condition encodings while evaluating fresh control contexts."""
        u, v, singular = [prepared[k][ids] for k in ['u', 'v', 'singular']]
        z0 = self.control_encoder(torch.cat([control, std], 1))
        linear = self._apply_slot_operators(z0, u, v, singular)*prepared['mask3'][ids]
        shift = linear+prepared['bias'][ids]*prepared['mask3'][ids]
        double = prepared['double'][ids]
        ab = self._apply_single_operator(shift[:, 1], u[:, 0], v[:, 0], singular[:, 0])*double
        ba = self._apply_single_operator(shift[:, 0], u[:, 1], v[:, 1], singular[:, 1])*double
        pair = F.softplus(self.composition_gain_raw)*.5*(ab+ba)
        ad, pd = self.additive_residual_decoder, self.pair_residual_decoder
        additive = torch.matmul(ad.latent_context(shift.sum(1)), prepared['targets'][0].T)*ad.target_scale
        paired = double*torch.matmul(pd.latent_context(pair), prepared['targets'][1].T)*pd.target_scale
        anchor = prepared['anchor'][ids]
        additive, paired = apply_sparse_residual_guard(
            additive_residual=additive*self.additive_residual_output_scale,
            pair_residual=paired*self.pair_residual_output_scale,
            control_mean=control, anchor_delta=anchor, is_training=False)
        mean = control+anchor+torch.sigmoid(self.single_residual_gain_raw)*additive+torch.sigmoid(self.pair_residual_gain_raw)*paired
        return mean, torch.cat([prepared['features'][ids], z0], -1)


class DistributionHead(nn.Module):
    """Learn a signed zero-atom law whose expectation is the supplied mean."""

    def __init__(self, *, embeddings, feature_dim, global_control_mean, statistics, seed):
        super().__init__()
        self.register_buffer("gene_embeddings", embeddings.detach())
        self.register_buffer("scale", torch.as_tensor(statistics["scale"], dtype=torch.float32))
        self.register_buffer("amplitude", torch.as_tensor(statistics["amplitude"], dtype=torch.float32))
        self.register_buffer("occupancy_initial", torch.as_tensor(statistics["occupancy"], dtype=torch.float32))
        self.register_buffer("rms", torch.as_tensor(statistics["rms"], dtype=torch.float32))
        self.register_buffer("control_mean", global_control_mean.detach().clone().float())
        width = 32
        with torch.random.fork_rng(devices=[]):
            self.condition_projection = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width), nn.GELU())
            self.gene_projection = nn.Sequential(nn.LayerNorm(embeddings.shape[1]), nn.Linear(embeddings.shape[1], width), nn.GELU())
            self.coordinate_projection = nn.Linear(4, width)
            self.output = nn.Linear(width, 7)
            self.gene_offset = nn.Parameter(torch.zeros(len(self.scale), 7))
            generator = torch.Generator(device="cpu").manual_seed(int(seed)+91000)
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
                    bound = 1/math.sqrt(layer.in_features)
                    nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
            nn.init.normal_(self.output.weight, mean=0., std=.01/math.sqrt(width), generator=generator)
            nn.init.zeros_(self.output.bias)
        self.parameter_seed = int(seed)+91000
        with torch.no_grad():
            self.gene_offset[:, 0].copy_((torch.log(self.occupancy_initial)-torch.log1p(-self.occupancy_initial)))
            self.gene_offset[:, 1:3].fill_(float(torch.log(torch.tensor(.1))-torch.log1p(-torch.tensor(.1))))


    def forward(self, mean, features, genes, gene_code=None):
        mean, features, genes = mean.detach().float(), features.detach().float(), genes.long()
        scale = self.scale[genes]
        context = self.condition_projection(features)[:, None, :]
        code = self.gene_projection(self.gene_embeddings.detach()) if gene_code is None else gene_code
        local = torch.stack([mean/scale, self.control_mean[genes]/scale,
                             self.rms[genes]/scale, self.occupancy_initial[genes]], -1)
        latent = F.gelu(context+code[genes]+self.coordinate_projection(local))
        raw = (self.output(latent)+self.gene_offset[genes]).double()
        mean = mean.double()
        unit, amplitude = self.scale[genes].double(), self.amplitude[genes].double()
        ratio = mean.abs()/(mean.abs()+amplitude)
        q = 1e-4+(1-2e-4)*torch.sigmoid(raw[..., 0])
        probability = ratio+(1-ratio)*q
        budget = 10*unit*torch.sigmoid(raw[..., 1])
        independent_scale = budget*torch.exp(-.5*F.softplus(raw[..., 2]))
        shared_scale = budget*torch.exp(-.5*F.softplus(-raw[..., 2]))
        loading = 3*torch.tanh(raw[..., 3:])
        squared = loading.square().sum(-1)
        nonlinear_variance = (2/math.pi)*torch.asin(squared/(1+squared))
        slab_variance = independent_scale.square()+shared_scale.square()*nonlinear_variance
        return dict(probability=probability, sigma=independent_scale, shared_scale=shared_scale,
                    loading=loading, location=mean/probability,
                    variance=mean.square()*(1-probability)/probability+probability*slab_variance)

    def sample(self, law, *, normal, uniform_gate, shared):
        nonlinear = torch.erf((law['loading']*shared[:, None, :]).sum(-1)/math.sqrt(2))
        active = law['location']+law['sigma']*normal+law['shared_scale']*nonlinear
        gate = uniform_gate < law['probability']
        return torch.where(gate, active, torch.zeros_like(active)), gate, active
