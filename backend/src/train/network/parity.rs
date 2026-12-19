//! Optional numerical regression against the upstream full-batch graph.
use super::*;
use crate::{checkpoint, resources, train::template};
use std::path::PathBuf;

#[test]
#[ignore = "requires upstream training fixtures and official G/D weights"]
fn training_gradients() -> Result<()> {
    let dir = PathBuf::from(std::env::var("APPLIO_FIXTURES")?);
    let read = |key: &str| Tensor::read_npy(dir.join(format!("{key}.npy")));
    let cpu = Device::Cpu;
    for (name, vocoder, sr) in [
        ("hifi", Vocoder::Hifi, 40000),
        ("refine", Vocoder::Refine, 32000),
    ] {
        let (g, d) = resources::pretrained(vocoder, sr)?;
        let params = checkpoint::load(g, cpu)?.weights;
        let mut h: Hyper = serde_json::from_value(template(sr as u32)?)?;
        h.train.segment_size = 32 * h.data.hop_length;
        let c = h.config(vocoder, params["emb_g.weight"].size()[0])?;
        let generator = Synthesizer::new(c, Some(params), cpu, true)?;
        let disc = MultiPeriod::new(vocoder, Some(checkpoint::load(d, cpu)?.weights), cpu)?;
        optim::trainable(&disc.params, false);
        let worker = Worker::new(generator, disc, &h, cpu, Precision::Fp32, false, false);
        let batch = Batch {
            width: 32,
            lengths: Tensor::from_slice(&[32i64]),
            speakers: Tensor::from_slice(&[0i64]),
            phone: read("p")?,
            pitch: read("pitch")?,
            hz: read("f")?,
            spec: read(&format!("{name}_spec"))?,
            wave: read(&format!("{name}_real"))?,
        };
        tch::manual_seed(456);
        let out = worker.forward(batch, &h)?;
        let expected = read(&format!("{name}_generated"))?;
        assert!(
            out.fake.allclose(&expected, 1e-4, 2e-5, false),
            "{name} generator"
        );
        let disc_loss = tch::no_grad(|| {
            worker
                .discriminator
                .branches
                .iter()
                .map(|branch| {
                    branch.forward(&out.real).adversarial(true)
                        + branch.forward(&out.fake).adversarial(false)
                })
                .reduce(|a, b| a + b)
                .unwrap()
        });
        let losses = Tensor::cat(
            &[
                disc_loss.unsqueeze(0),
                worker.backward_generator(out, &h, 1.),
            ],
            0,
        );
        let target = read(&format!("{name}_losses"))?;
        eprintln!("{name} [discriminator, adversarial, feature, mel, KL] {losses:?} vs {target:?}");
        assert!(losses.allclose(&target, 1e-5, 1e-5, false), "{name} losses");
        let post = if vocoder == Vocoder::Hifi {
            "dec.conv_post.weight"
        } else {
            "dec.conv_post.weight_v"
        };
        for key in [
            "enc_p.emb_phone.weight",
            "enc_q.pre.weight",
            post,
            "emb_g.weight",
        ] {
            let grad = worker.generator.params[key].grad();
            let reference = read(&format!("{name}_grad_{key}"))?;
            let relative = (&grad - &reference).norm().double_value(&[])
                / reference.norm().double_value(&[]).max(1e-10);
            eprintln!("{name} {key} relative gradient error {relative:.9}");
            assert!(relative < 5e-4, "{name} {key} gradient mismatch");
        }
    }
    Ok(())
}
