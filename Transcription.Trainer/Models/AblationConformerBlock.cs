using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Transcription.Trainer.Models;

/// <summary>
/// Conformer block with symmetric ablation mixer replacing self-attention.
/// Layout: +½FFN1 → +AblationMixer(gated) → +ConvModule → +½FFN2 → LayerNorm
/// </summary>
public class AblationConformerBlock : Module<Tensor, Tensor>
{
    private readonly Sequential _ffn1;
    private readonly LayerNorm _normFfn1;
    private readonly AblationMixer _mixer;
    private readonly Linear _wGate;
    private readonly LayerNorm _normMix;
    private readonly Dropout _dropMix;
    private readonly ConvModule _conv;
    private readonly Sequential _ffn2;
    private readonly LayerNorm _normFfn2;
    private readonly LayerNorm _normOut;

    public AblationConformerBlock(GrassmannConfig config, int layerIdx = 0)
        : base($"AblationConformerBlock_{layerIdx}")
    {
        var d = config.DModel;

        // Half-step FFN 1
        _ffn1 = Sequential(
            Linear(d, config.DFf), SiLU(), Dropout(config.Dropout),
            Linear(config.DFf, d), Dropout(config.Dropout));
        _normFfn1 = LayerNorm(d);

        // Symmetric ablation mixer with gated fusion
        _mixer = new AblationMixer(d, config.RReduced, config.WindowOffsets,
            twoSided: config.TwoSided, eps: config.Eps);
        _wGate = Linear(2 * d, d);
        _normMix = LayerNorm(d);
        _dropMix = Dropout(config.Dropout);

        // ConvModule
        _conv = new ConvModule(d, config.ConvKernelSize, config.Dropout);

        // Half-step FFN 2
        _ffn2 = Sequential(
            Linear(d, config.DFf), SiLU(), Dropout(config.Dropout),
            Linear(config.DFf, d), Dropout(config.Dropout));
        _normFfn2 = LayerNorm(d);

        // Final LayerNorm
        _normOut = LayerNorm(d);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        // Half-step FFN 1
        x = x + 0.5f * _ffn1.forward(_normFfn1.forward(x));

        // Symmetric mixer with gated fusion
        var g = _mixer.forward(x);
        var u = cat([x, g], dim: -1);
        var alpha = sigmoid(_wGate.forward(u));
        var mixed = x + (1 - alpha) * (g - x);
        x = x + _dropMix.forward(_normMix.forward(mixed));

        // ConvModule
        x = x + _conv.forward(x);

        // Half-step FFN 2
        x = x + 0.5f * _ffn2.forward(_normFfn2.forward(x));

        // Final LayerNorm
        return _normOut.forward(x);
    }
}
