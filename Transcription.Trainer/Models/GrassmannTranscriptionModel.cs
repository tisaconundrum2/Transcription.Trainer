using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Transcription.Trainer.Models;

/// <summary>
/// Full CTC model: Conv2dSubsampling → PosEnc → N × AblationConformerBlock → CTC head.
/// Uses symmetric-product ablation mixer (not Plücker).
/// </summary>
public class GrassmannTranscriptionModel : Module<Tensor, Tensor>
{
    private readonly GrassmannConfig _config;
    private readonly Conv2dSubsampling _frontend;
    private readonly PositionalEncoding _posEnc;
    private readonly ModuleList<AblationConformerBlock> _layers;
    private readonly Linear _outputProj;

    public GrassmannTranscriptionModel(GrassmannConfig config) : base("GrassmannTranscriptionModel")
    {
        _config = config;

        _frontend = new Conv2dSubsampling(config.NMels, config.ConvChannels, config.DModel);
        _posEnc = new PositionalEncoding(config.DModel, config.MaxSeqLen, config.Dropout);

        var layers = new AblationConformerBlock[config.NLayers];
        for (int i = 0; i < config.NLayers; i++)
            layers[i] = new AblationConformerBlock(config, i);
        _layers = new ModuleList<AblationConformerBlock>(layers);

        _outputProj = Linear(config.DModel, config.VocabSize);

        RegisterComponents();
    }

    /// <returns>Log probs in CTC format: (T', B, vocab_size)</returns>
    public override Tensor forward(Tensor mel)
    {
        // mel: (B, nMels, T)
        var x = _frontend.forward(mel);
        x = _posEnc.forward(x);

        foreach (var layer in _layers)
            x = layer.forward(x);

        var logits = _outputProj.forward(x); // (B, T', vocab)
        var logProbs = logits.log_softmax(dim: -1);
        return logProbs.transpose(0, 1); // (T', B, vocab) for CTC
    }

    /// <summary>Compute output sequence lengths after conv subsampling.</summary>
    public Tensor GetOutputLengths(Tensor inputLengths)
    {
        // Two 3x3 stride-2 convs: out = (in - 1) / 2 per conv
        var lengths = inputLengths;
        for (int i = 0; i < 2; i++)
            lengths = (lengths - 1) / 2;
        return lengths;
    }
}
