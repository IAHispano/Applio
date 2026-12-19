//! Interchange PyTorch's position-based AdamW state with named Rust moments.
use super::*;

pub struct AdamState<'a> {
    pub moments: &'a Weights,
    pub step: u64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub lr: f64,
}

pub(super) fn normalized(name: &str) -> String {
    name.strip_prefix("module.")
        .unwrap_or(name)
        .replace(".parametrizations.weight.original0", ".weight_g")
        .replace(".parametrizations.weight.original1", ".weight_v")
}

/// PyTorch optimizer IDs follow the module registration order, *not*
/// lexicographic state-dict order. Within a parametrized convolution the
/// bias is registered first, followed by the magnitude and direction.
pub(super) fn ordered_names(model: &Weights) -> Vec<&str> {
    let refine = model.contains_key("dec.m_source.merge.0.weight");
    let mut keys: Vec<_> = model.keys().map(String::as_str).collect();
    keys.sort_by_cached_key(|name| {
        name.split('.')
            .map(|s| -> u32 {
                match s {
                    "enc_p" => 0,
                    "dec" => 1,
                    "enc_q" => 2,
                    "flow" => 3,
                    "emb_g" => 4,
                    "emb_phone" => 0,
                    "emb_pitch" => 1,
                    "encoder" => 2,
                    "proj" => 3,
                    "attn_layers" => 0,
                    "norm_layers_1" => 1,
                    "ffn_layers" => 2,
                    "norm_layers_2" => 3,
                    "emb_rel_k" => 0,
                    "emb_rel_v" => 1,
                    "conv_q" => 2,
                    "conv_k" => 3,
                    "conv_v" => 4,
                    "conv_o" => 5,
                    "conv_1" | "conv1" | "convs1" => 0,
                    "conv_2" | "conv2" | "convs2" => 1,
                    "gamma" | "weight" => 0,
                    "beta" | "bias" => 1,
                    "weight_g" => 2,
                    "weight_v" => 3,
                    "pre" => 0,
                    "enc" => 1,
                    "post" => 2,
                    "in_layers" => 0,
                    "res_skip_layers" => 1,
                    "cond_layer" => 2,
                    "m_source" => 0,
                    "conv_pre" | "pre_conv" => 1,
                    "ups" | "upsamples" | "downsample_blocks" => 2,
                    "noise_convs" | "mel_conv" => 3,
                    "mrfs" | "resblocks" => 4,
                    "cond" if refine => 4,
                    "upsample_conv_blocks" => 5,
                    "conv_post" => 6,
                    "cond" => 7,
                    "input_conv" | "convs" => 0,
                    "blocks" => 1,
                    _ => s.parse().unwrap_or(0),
                }
            })
            .collect::<Vec<_>>()
    });
    keys
}

impl Reader {
    pub(super) fn adam(
        &mut self,
        model: Id,
        optimizer: Id,
        device: Device,
        meta: &mut Value,
    ) -> Result<Weights> {
        let mut out = Weights::new();
        let data = self.tree.dict(optimizer)?;
        let Some(&state) = data.get("state") else {
            return Ok(out);
        };
        let states = self.tree.dict(state)?.clone();
        if states.is_empty() {
            return Ok(out);
        }
        let groups = self.tree.seq(
            *data
                .get("param_groups")
                .context("missing optimizer groups")?,
        )?;
        ensure!(groups.len() == 1, "expected one AdamW parameter group");
        let group = self.tree.dict(groups[0])?;
        let ids = self.tree.seq(
            *group
                .get("params")
                .context("missing optimizer parameter IDs")?,
        )?;
        let ids = ids
            .iter()
            .map(|&i| self.tree.int(i))
            .collect::<Result<Vec<_>>>()?;
        let names = if let Some(&slot) = group.get("param_names") {
            self.tree
                .seq(slot)?
                .iter()
                .map(|&i| Ok(normalized(self.tree.string(i)?)))
                .collect::<Result<Vec<_>>>()?
        } else {
            // The archive stores tensors in state_dict order. Node IDs are
            // assigned as each tensor is encountered by the pickle decoder.
            let mut tensors = self
                .tree
                .dict(model)?
                .iter()
                .filter(|(_, slot)| matches!(self.tree.get(**slot), Node::Tensor(_)))
                .collect::<Vec<_>>();
            tensors.sort_by_key(|(_, slot)| **slot);
            tensors
                .into_iter()
                .map(|(name, _)| normalized(name))
                .collect::<Vec<_>>()
        };
        ensure!(
            names.len() == ids.len(),
            "optimizer and model have different parameter counts"
        );
        let mut step = None;
        for (name, id) in names.into_iter().zip(ids) {
            let slot = states
                .get(&id.to_string())
                .with_context(|| format!("missing AdamW state for {name}"))?;
            let entry = self.tree.dict(*slot)?.clone();
            for (field, prefix) in [("exp_avg", "m"), ("exp_avg_sq", "v")] {
                let tensor =
                    self.tensor(*entry.get(field).context("incomplete AdamW state")?, device)?;
                ensure!(
                    out.insert(format!("{prefix}.{name}"), tensor).is_none(),
                    "duplicate AdamW parameter {name}"
                );
            }
            if step.is_none()
                && let Some(&s) = entry.get("step")
            {
                let val = match self.tree.get(s) {
                    Node::Tensor(_) => self.tensor(s, Device::Cpu)?.double_value(&[]),
                    Node::Scalar(v) => v.as_f64().context("invalid optimizer step")?,
                    _ => bail!("invalid optimizer step"),
                };
                ensure!(val >= 0. && val.is_finite(), "invalid optimizer step");
                step = Some(val as u64);
            }
        }
        if meta["step"].is_null()
            && let Some(step) = step
        {
            meta["step"] = json!(step);
        }
        Ok(out)
    }
}
