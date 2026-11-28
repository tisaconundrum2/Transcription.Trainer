using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Transcription.Trainer.Models;

/// <summary>
/// Symmetric-product mixer — mean-first (anchored) form.
/// Drop-in replacement for GrassmannMixer using symmetric products instead of Plücker coordinates.
/// </summary>
public class AblationMixer : Module<Tensor, Tensor>
{
    private readonly int[] _offsets;
    private readonly bool _twoSided;
    private readonly float _eps;
    private readonly Linear _wRed;
    private readonly SymmetricEncoder _encoder;
    private readonly Linear _wPlu;

    public AblationMixer(int d, int r, int[] offsets, bool twoSided = false, float eps = 1e-8f)
        : base("AblationMixer")
    {
        _offsets = offsets;
        _twoSided = twoSided;
        _eps = eps;

        _wRed = Linear(d, r);
        _encoder = new SymmetricEncoder(r, eps);
        _wPlu = Linear(r * (r - 1) / 2, d);

        RegisterComponents();
    }

    /// <summary>|a|²|b|² + (a·b)² - 2·Σ(aᵢ²·bᵢ²)</summary>
    private static Tensor SymmetricNormSq(Tensor a, Tensor b)
    {
        var aa = (a * a).sum(-1, keepdim: true);
        var bb = (b * b).sum(-1, keepdim: true);
        var ab = (a * b).sum(-1, keepdim: true);
        return aa * bb + ab * ab - 2 * (a * a * b * b).sum(-1, keepdim: true);
    }

    public override Tensor forward(Tensor h)
    {
        var (B, L, D) = (h.shape[0], h.shape[1], h.shape[2]);
        var z = _wRed.forward(h);

        var partner = zeros_like(z);
        var count = zeros(1, L, 1, dtype: z.dtype, device: z.device);

        foreach (var delta in _offsets)
        {
            if (delta >= L) continue;

            var earlier = z[.., ..^delta, ..];
            var later = z[.., delta.., ..];

            var w = SymmetricNormSq(earlier, later).clamp_min(0).sqrt().clamp_min(_eps).reciprocal();

            using (no_grad())
            {
                // We need to do in-place-like accumulation via indexing
            }
            partner[.., delta.., ..] += w * earlier;
            count[.., delta.., ..] += 1;

            if (_twoSided)
            {
                // flip=+1 for symmetric: no sign flip needed
                partner[.., ..^delta, ..] += w * later;
                count[.., ..^delta, ..] += 1;
            }
        }

        count = count.clamp_min(1);
        var avgPartner = partner / count;
        var pFinal = _encoder.forward(z, avgPartner);
        return _wPlu.forward(pFinal);
    }
}
