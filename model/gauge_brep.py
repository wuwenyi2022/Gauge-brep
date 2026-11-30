"""Frozen Gauge-BRep: contextual D4 orbit fusion and invariant relations.

Only the selected architecture and its two task heads are exposed here. Source
classes were extracted from the actual gau-11/gau-31 experiment factories.
"""
import torch
from torch import nn
from .ribrt.model_core import RIBRT
from .ribrt.encoders import SurfaceEncoder
from .ribrt.gauge import d4_transform
class _ContextOrbitBase(nn.Module):

    def __init__(self, width=128, heads=4):
        super().__init__()
        self.width, self.heads = (width, heads)
        self.base = SurfaceEncoder(7, width)
        self.query = nn.Sequential(nn.Linear(width * 2, width), nn.LayerNorm(width), nn.GELU())
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.fusion = nn.Sequential(nn.Linear(2 * width, width, bias=False), nn.LayerNorm(width), nn.GELU())

    def forward(self, x, graph):
        import dgl.function as fn
        orbit = torch.cat([d4_transform(x, k, layout='nchw') for k in range(8)])
        h = self.base(orbit).reshape(8, len(x), self.width).permute(1, 0, 2)
        invariant = h.mean(1)
        with graph.local_scope():
            graph.ndata['_orbit_inv'] = invariant
            graph.update_all(fn.copy_u('_orbit_inv', '_message'), fn.mean('_message', '_neighbor'))
            neighbor = graph.ndata['_neighbor']
        q = self.query(torch.cat([invariant, neighbor], -1)).reshape(len(x), self.heads, -1)
        keys = self.key(h).reshape(len(x), 8, self.heads, -1)
        values = self.value(h).reshape(len(x), 8, self.heads, -1)
        score = (keys * q[:, None]).sum(-1) / (self.width // self.heads) ** 0.5
        weight = score.float().softmax(1).to(values.dtype)
        pooled = (weight[..., None] * values).sum(1).reshape(len(x), self.width)
        return invariant + self.fusion(torch.cat([invariant, pooled], -1))

class ContextOrbitMeanMaxEncoder(_ContextOrbitBase):
    """Context D4 encoder with learned mean/max/attention fusion.

    The three statistics are all symmetric over the D4 orbit, so the output
    remains invariant to per-face D4 reindexing while retaining strong local
    responses that are discarded by a mean-only context encoder.
    """
    def __init__(self, width=128, heads=4):
        super().__init__(width=width, heads=heads)
        self.fusion = nn.Sequential(nn.Linear(3 * width, width, bias=False),
                                    nn.LayerNorm(width), nn.GELU())

    def forward(self, x, graph):
        import dgl.function as fn
        orbit = torch.cat([d4_transform(x, k, layout="nchw") for k in range(8)])
        h = self.base(orbit).reshape(8, len(x), self.width).permute(1, 0, 2)
        invariant = h.mean(1)
        maximum = h.amax(1)
        with graph.local_scope():
            graph.ndata['_orbit_inv'] = invariant
            graph.update_all(fn.copy_u('_orbit_inv', '_message'), fn.mean('_message', '_neighbor'))
            neighbor = graph.ndata['_neighbor']
        q = self.query(torch.cat([invariant, neighbor], -1)).reshape(len(x), self.heads, -1)
        keys = self.key(h).reshape(len(x), 8, self.heads, -1)
        values = self.value(h).reshape(len(x), 8, self.heads, -1)
        score = (keys * q[:, None]).sum(-1) / (self.width // self.heads) ** .5
        weight = score.float().softmax(1).to(values.dtype)
        pooled = (weight[..., None] * values).sum(1).reshape(len(x), self.width)
        return invariant + self.fusion(torch.cat([invariant, maximum, pooled], -1))

class InvariantGeomTokenEncoder(nn.Module):
    # Per-face token from rotation/translation/scale-invariant relations.
    def __init__(self, rel_width=32, output_width=32):
        super().__init__()
        # Pool the four invariant scalars before the MLP. This keeps the
        # token expressive while avoiding a second O(N^2) relation MLP; the
        # Transformer still applies its own per-pair geometry bias.
        self.fusion = nn.Sequential(
            nn.LayerNorm(8), nn.Linear(8, output_width), nn.GELU(),
            nn.Linear(output_width, output_width, bias=False),
        )

    def forward(self, geom_rel, valid_mask, counts):
        # geom_rel is [B,Nmax,Nmax,4]; pool over the relation key j.
        key_valid = valid_mask[:, None, :, None]
        weights = key_valid.to(dtype=geom_rel.dtype)
        denom = weights.sum(2).clamp_min(1.0)
        mean_rel = (geom_rel * weights).sum(2) / denom
        maximum = geom_rel.masked_fill(~key_valid, torch.finfo(geom_rel.dtype).min).amax(2)
        maximum = torch.where(torch.isfinite(maximum), maximum,
                              torch.zeros_like(maximum))
        node = self.fusion(torch.cat((mean_rel, maximum), dim=-1))
        outs = []
        for b, n in enumerate(counts.detach().cpu().tolist()):
            outs.append(node[b, :int(n)])
        return torch.cat(outs, dim=0)

class ContextGaugeInvariantGeom(RIBRT):
    # Globalattr variant using invariant geometry tokens and attention bias.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.invariant_geom_encoder = InvariantGeomTokenEncoder(32, 32)
        self.attr_token_fusion = nn.Sequential(
            nn.Linear(64, 32, bias=False), nn.LayerNorm(32), nn.GELU()
        )

    def forward(self, graph):
        with graph.local_scope():
            uv = graph.ndata[self.uv_key].permute(0, 3, 1, 2).contiguous()
            parts = [self.surf_encoder(uv, graph)]
            vg = graph.ndata['vision_grids'].permute(0, 3, 1, 2).contiguous()
            graph.ndata['vision_grids'] = vg
            parts.extend([self.ov_encoder(vg[:, self.ov_channels]),
                          self.iv_encoder(vg[:, self.iv_channels])])

            if 'face_feat' not in graph.ndata:
                raise RuntimeError('invgeom model requires face_feat')
            geom = graph.ndata.get('geom')
            if geom is None or geom.ndim != 2 or geom.shape[1] < 6:
                raise RuntimeError('invgeom model requires graph.ndata[geom] with 6 channels')
            attr = graph.ndata['face_feat'][:, :7].clone()
            attr[:, 5] = torch.log1p(attr[:, 5].clamp_min(0))
            face_token = self.face_attr_encoder(attr)

            counts = graph.batch_num_nodes().to(face_token.device)
            nmax = int(counts.max().item())
            valid = (torch.arange(nmax, device=face_token.device)[None, :] < counts[:, None])
            # Reuse RelationTransformer's exact geometry construction.
            geom_rel = self.graph_encoder._build_geometry_relations(
                graph, counts, nmax, face_token.device
            )
            geom_token = self.invariant_geom_encoder(geom_rel, valid, counts)
            parts.append(self.attr_token_fusion(torch.cat([face_token, geom_token], dim=1)))

            hidden = self.shared_fc(torch.cat(parts, 1))
            _, whole = self.graph_encoder(graph, hidden)
            return self.clf(whole)

class FinalFusionInvariantGeom(ContextGaugeInvariantGeom):
    def _ensure_geom(self, g):
        if 'geom' in g.ndata and g.ndata['geom'].shape[-1] >= 6:
            return
        raw=g.ndata['x'].float(); pts=raw[..., :3].reshape(raw.shape[0],-1,3); nrm=raw[...,3:6].reshape(raw.shape[0],-1,3); valid=(raw[...,6]>0.5).reshape(raw.shape[0],-1)
        w=valid.to(pts.dtype); w=torch.where(w.sum(1,keepdim=True)<0.5,torch.ones_like(w),w); den=w.sum(1,keepdim=True).clamp_min(1.)
        centers=(pts*w[...,None]).sum(1)/den; normals=torch.nn.functional.normalize((nrm*w[...,None]).sum(1)/den,dim=-1,eps=1e-6)
        counts=g.batch_num_nodes().detach().cpu().tolist(); off=0; out=[]
        for n in counts:
            n=int(n); c=centers[off:off+n]; c=c-c.mean(0,keepdim=True); scale=c.square().sum(-1).mean().sqrt().clamp_min(1e-3); out.append(torch.cat((c/scale,normals[off:off+n]),-1)); off+=n
        g.ndata['geom']=torch.cat(out,0)
    def forward(self, graph):
        self._ensure_geom(graph)
        with graph.local_scope():
            uv=graph.ndata[self.uv_key].permute(0,3,1,2).contiguous()
            parts=[self.surf_encoder(uv,graph)]
            vg=graph.ndata['vision_grids'].permute(0,3,1,2).contiguous(); graph.ndata['vision_grids']=vg
            parts.extend([self.ov_encoder(vg[:,self.ov_channels]),self.iv_encoder(vg[:,self.iv_channels])])
            attr=graph.ndata['face_feat'][:,:7].clone(); attr[:,5]=torch.log1p(attr[:,5].clamp_min(0)); face_token=self.face_attr_encoder(attr)
            counts=graph.batch_num_nodes().to(face_token.device); nmax=int(counts.max().item()); valid=(torch.arange(nmax,device=face_token.device)[None,:]<counts[:,None])
            geom_rel=self.graph_encoder._build_geometry_relations(graph,counts,nmax,face_token.device)
            # same InvariantGeomTokenEncoder path as gau-1 final model
            geom_token=self.invariant_geom_encoder(geom_rel,valid,counts)
            parts.append(self.attr_token_fusion(torch.cat((face_token,geom_token),1)))
            hidden=self.shared_fc(torch.cat(parts,1)); node_emb,graph_emb=self.graph_encoder(graph,hidden)
            expanded=graph_emb.repeat_interleave(graph.batch_num_nodes().to(graph_emb.device),dim=0)
            return self.seg(torch.cat((node_emb,expanded),1))


ARCHITECTURE = "gauge_context_meanmax_globalattr_invgeom"

def make_model(num_classes: int, task: str = "classification"):
    """Build the selected architecture with its original initialization order.

    Classification: SolidLetters (26), TMCAD (10).
    Segmentation: Fusion360 Gallery (8), MFCAD++ (25), MFInstSeg (25).
    Existing experimental state dictionaries load with strict=True.
    """
    if task not in {"classification", "segmentation"}:
        raise ValueError("task must be classification or segmentation")
    cls = ContextGaugeInvariantGeom if task == "classification" else FinalFusionInvariantGeom
    m = cls(num_classes=num_classes, vision=True, local_uv=True,
        segmentation=(task == "segmentation"), use_face_feat=True,
        backbone="ri_brt", gauge_uv=True, gauge_pool="mean", dropout=0.1,
        transformer_layers=4, transformer_hidden=128, transformer_heads=4,
        use_topo_bias=True, use_vis_bias=True, use_joint_bias=True,
        use_geom_bias=True, graph_pool="max_avg", relation_bias_init="local",
        view_dropout=0.0, token_dropout=0.0)
    m.surf_encoder = ContextOrbitMeanMaxEncoder()
    return m
