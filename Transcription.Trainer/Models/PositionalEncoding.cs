using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Transcription.Trainer.Models;

/// <summary>Sinusoidal positional encoding — precomputed as float[] to avoid TorchSharp buffer issues.</summary>
public class PositionalEncoding : Module<Tensor, Tensor>
{
    private readonly Dropout _dropout;
    private readonly float[] _peData;
    private readonly int _maxLen;
    private readonly int _dModel;

    public PositionalEncoding(int dModel, int maxLen = 5000, float dropout = 0.1f)
        : base("PositionalEncoding")
    {
        _dropout = Dropout(dropout);
        _maxLen = maxLen;
        _dModel = dModel;

        _peData = new float[maxLen * dModel];
        for (int pos = 0; pos < maxLen; pos++)
        {
            for (int i = 0; i < dModel / 2; i++)
            {
                var angle = (float)(pos / Math.Pow(10000.0, 2.0 * i / dModel));
                _peData[pos * dModel + 2 * i] = MathF.Sin(angle);
                _peData[pos * dModel + 2 * i + 1] = MathF.Cos(angle);
            }
        }

        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        var seqLen = (int)x.shape[1];
        using var pe = from_array(_peData.AsMemory(0, seqLen * _dModel).ToArray())
            .reshape(1, seqLen, _dModel)
            .to(x.device);
        x = x + pe;
        return _dropout.forward(x);
    }
}
