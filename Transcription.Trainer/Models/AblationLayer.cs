using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Transcription.Trainer.Models;

/// <summary>
/// One encoder layer: symmetric mixer + gated fusion + LayerNorm + FFN.
/// Drop-in replacement for CausalGrassmannLayer.
/// </summary>
public class AblationLayer : Module<Tensor, Tensor>
{
    private readonly AblationMixer _mixer;
    private readonly Linear _wGate;
    private readonly LayerNorm _normMix;
    private readonly Dropout _dropoutMix;
    private readonly Sequential _ffn;
    private readonly LayerNorm _normFfn;

    public AblationLayer(GrassmannConfig config, int layerIdx = 0) : base($"AblationLayer_{layerIdx}")
    {
        var d = config.DModel;

        _mixer = new AblationMixer(d, config.RReduced, config.WindowOffsets,
            twoSided: config.TwoSided, eps: config.Eps);
        _wGate = Linear(2 * d, d);
        _normMix = LayerNorm(d);
        _dropoutMix = Dropout(config.Dropout);

        _ffn = Sequential(
            Linear(d, config.DFf),
            GELU(),
            Dropout(config.Dropout),
            Linear(config.DFf, d),
            Dropout(config.Dropout)
        );
        _normFfn = LayerNorm(d);

        RegisterComponents();
    }

    public override Tensor forward(Tensor h)
    {
        var g = _mixer.forward(h);

        var u = cat([h, g], dim: -1);
        var alpha = sigmoid(_wGate.forward(u));
        var hMix = h + (1 - alpha) * (g - h);

        var hHat = _normMix.forward(h + _dropoutMix.forward(hMix));
        var hOut = _normFfn.forward(hHat + _ffn.forward(hHat));
        return hOut;
    }
}
