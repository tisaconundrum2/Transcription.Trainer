using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Transcription.Trainer.Models;

/// <summary>Sinusoidal positional encoding.</summary>
public class PositionalEncoding : Module<Tensor, Tensor>
{
    private readonly Dropout _dropout;
    private readonly Tensor _pe;

    public PositionalEncoding(int dModel, int maxLen = 5000, float dropout = 0.1f)
        : base("PositionalEncoding")
    {
        _dropout = Dropout(dropout);

        var pe = zeros(maxLen, dModel);
        var position = arange(0, maxLen, dtype: ScalarType.Float32).unsqueeze(1);
        var divTerm = exp(arange(0, dModel, 2, dtype: ScalarType.Float32) * (-Math.Log(10000.0) / dModel));

        var sinVals = sin(position * divTerm);
        var cosVals = cos(position * divTerm);
        // Interleave sin/cos into even/odd columns
        pe[TensorIndex.Colon, TensorIndex.Slice(0, null, 2)] = sinVals;
        pe[TensorIndex.Colon, TensorIndex.Slice(1, null, 2)] = cosVals;

        _pe = pe.unsqueeze(0).detach(); // (1, maxLen, dModel)
        register_buffer("pe", _pe);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        x = x + _pe.narrow(1, 0, x.shape[1]);
        return _dropout.forward(x);
    }
}
