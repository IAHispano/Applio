use super::{
    graph::{Graph, V},
    proto::{Attribute as A, BATCH, FLOAT, FRAMES, I64},
};
use anyhow::Result;

impl Graph {
    /// Relative keys and values have 21 learned positions. Scatter just
    /// that band into a padded attention matrix. Gather its diagonal band
    /// again after softmax, including when the utterance has fewer than
    /// eleven frames. This avoids a [frames,frames,head_dim] allocation.
    fn attention(&self, x: V, mask: V, valid: V, relative: V, i: usize) -> Result<V> {
        let m = &self.config.model;
        let (h, d) = (m.n_heads, m.hidden_channels / m.n_heads);
        let prefix = "enc_p.encoder";
        let a = format!("{prefix}.attn_layers.{i}");
        let project = |name: &str| -> Result<V> {
            let projected = self.conv(x, &format!("{a}.conv_{name}"))?;
            Ok(self.transpose(self.reshape(projected, &[0, h, d, -1]), &[0, 1, 3, 2]))
        };
        let q = self.scale(project("q")?, 1. / (d as f32).sqrt());
        let k = project("k")?;
        let v = project("v")?;
        let scores = self.matmul(q, self.transpose(k, &[0, 1, 3, 2]));
        let rel_k = self.param(&format!("{a}.emb_rel_k"))?;
        let projected = self.matmul(q, self.swap(rel_k));
        let indices = self.binary("Expand", relative, self.unary("Shape", projected));
        let pad = |t| self.pad(t, &[0, 0, 0, 10, 0, 0, 0, 10]);
        let updates = self.op(
            "ScatterElements",
            &[pad(self.scale(scores, 0.)), indices, projected],
            vec![A::int("axis", 3)],
        );
        let scores = self.add(scores, self.slice(updates, 3, 10, -10));
        let scores = self.op("Where", &[valid, scores, self.float(-1e4)], vec![]);
        let weights = self.op("Softmax", &[scores], vec![A::int("axis", -1)]);
        let band = self.op(
            "GatherElements",
            &[pad(weights), indices],
            vec![A::int("axis", 3)],
        );
        let rel_v = self.param(&format!("{a}.emb_rel_v"))?;
        let y = self.add(self.matmul(weights, v), self.matmul(band, rel_v));
        let y = self.reshape(
            self.transpose(y, &[0, 1, 3, 2]),
            &[0, m.hidden_channels, -1],
        );
        let y = self.conv(y, &format!("{a}.conv_o"))?;
        let x = self.norm(self.add(x, y), &format!("{prefix}.norm_layers_1.{i}"))?;
        let ff = format!("{prefix}.ffn_layers.{i}");
        let y = self.unary(
            "Relu",
            self.conv(self.mul(x, mask), &format!("{ff}.conv_1"))?,
        );
        let y = self.conv(self.mul(y, mask), &format!("{ff}.conv_2"))?;
        self.norm(
            self.add(x, self.mul(y, mask)),
            &format!("{prefix}.norm_layers_2.{i}"),
        )
    }

    fn inverse_flow(&self, mut z: V, mask: V, g: V) -> Result<V> {
        let m = &self.config.model;
        let h = m.hidden_channels;
        let width = m.inter_channels;
        let reverse = self.ints(&(0..width).rev().collect::<Vec<_>>());
        for i in [6, 4, 2, 0] {
            let p = format!("flow.flows.{i}");
            let (a, b) = self.split(self.gather(z, reverse, 1), width / 2);
            let mut x = self.mul(self.conv(a, &format!("{p}.pre"))?, mask);
            let cond = self.conv(g, &format!("{p}.enc.cond_layer"))?;
            let mut skips = Vec::new();
            for j in 0..3 {
                let y = self.conv(x, &format!("{p}.enc.in_layers.{j}"))?;
                let shift = self.slice(cond, 1, j * 2 * h, (j + 1) * 2 * h);
                let (t, s) = self.split(self.add(y, shift), h);
                let gates = self.mul(self.unary("Tanh", t), self.unary("Sigmoid", s));
                let y = self.conv(gates, &format!("{p}.enc.res_skip_layers.{j}"))?;
                if j == 2 {
                    skips.push(y);
                } else {
                    let (r, skip) = self.split(y, h);
                    x = self.mul(self.add(x, r), mask);
                    skips.push(skip);
                }
            }
            let y = self.mul(self.op("Sum", &skips, vec![]), mask);
            let shift = self.mul(self.conv(y, &format!("{p}.post"))?, mask);
            z = self.concat(&[a, self.mul(self.sub(b, shift), mask)], 1);
        }
        Ok(z)
    }

    pub fn synthesizer(&self) -> Result<V> {
        let m = &self.config.model;
        let phone = self.input("phone", FLOAT, &[BATCH, FRAMES, m.text_enc_hidden_dim]);
        let lengths = self.input("phone_lengths", I64, &[BATCH]);
        let sid = self.input("sid", I64, &[BATCH]);
        // A single retained fraction is shared by all examples in a batch.
        let rate = self.input("rate", FLOAT, &[1]);
        let g = self.unsqueeze(self.gather(self.param("emb_g.weight")?, sid, 0), 2);
        let mut x = self.linear(phone, "enc_p.emb_phone")?;
        let f0 = if self.config.f0 {
            let pitch = self.input("pitch", I64, &[BATCH, FRAMES]);
            x = self.add(
                x,
                self.gather(self.param("enc_p.emb_pitch.weight")?, pitch, 0),
            );
            Some(self.input("nsff0", FLOAT, &[BATCH, FRAMES]))
        } else {
            None
        };
        let n = self.gather(self.unary("Shape", phone), self.int(1), 0);
        let positions = self.op("Range", &[self.int(0), n, self.int(1)], vec![]);
        let valid = self.unsqueeze(
            self.binary("Less", positions, self.unsqueeze(lengths, 1)),
            1,
        );
        let mask = self.cast(valid, FLOAT);
        let attn = self.binary("And", self.unsqueeze(valid, 2), self.unsqueeze(valid, 3));
        let relative = self.add(
            self.unsqueeze(positions, 1),
            self.ints(&(0..21).collect::<Vec<_>>()),
        );
        let mut x = self.mul(
            self.swap(self.leaky(self.scale(x, (m.hidden_channels as f32).sqrt()), 0.1)),
            mask,
        );
        for i in 0..m.n_layers {
            x = self.attention(x, mask, attn, relative, i)?;
        }
        let x = self.mul(self.conv(self.mul(x, mask), "enc_p.proj")?, mask);
        let (mean, log) = self.split(x, m.inter_channels);
        let noise = self.unary("RandomNormalLike", mean);
        let z = self.add(
            mean,
            self.scale(self.mul(self.unary("Exp", log), noise), 0.66666),
        );
        let count = self.mul(self.sub(self.float(1.), rate), self.cast(n, FLOAT));
        // Avoid losing a frame to roundoff on exact k/N crop requests.
        let offset = self.cast(self.unary("Floor", self.add(count, self.float(1e-4))), I64);
        let crop = |x, axis| self.crop(x, axis, offset, self.ints(&[i64::MAX]));
        let mask = crop(mask, 2);
        let z = self.mul(crop(z, 2), mask);
        let z = self.mul(self.inverse_flow(z, mask, g)?, mask);
        let f0 = f0.map(|x| crop(x, 1));
        self.decode(z, f0, g)
    }
}
