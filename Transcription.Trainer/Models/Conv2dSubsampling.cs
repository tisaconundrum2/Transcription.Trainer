using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;

namespace Transcription.Trainer.Models;

/// <summary>
/// Conv2d subsampling from Conformer: two 3x3 stride-2 convolutions, 4x frame rate reduction.
/// </summary>
public class Conv2dSubsampling : Module<Tensor, Tensor>
{
    private readonly Conv2d _conv1;
    private readonly Conv2d _conv2;
    private readonly Linear _outProj;
    private readonly int _freqOut;
    private readonly int _channels;

    public Conv2dSubsampling(int nMels, int channels, int dModel) : base("Conv2dSubsampling")
    {
        _channels = channels;
        _conv1 = Conv2d(1, channels, kernel_size: 3, stride: 2);
        _conv2 = Conv2d(channels, channels, kernel_size: 3, stride: 2);
        // After two 3x3 stride-2 convs: freq = ((nMels - 1) / 2 - 1) / 2
        _freqOut = ((nMels - 1) / 2 - 1) / 2;
        _outProj = Linear(channels * _freqOut, dModel);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        // Input: (B, nMels, T) → (B, 1, T, nMels) for Conv2d
        x = x.transpose(1, 2).unsqueeze(1);
        x = relu(_conv1.forward(x));
        x = relu(_conv2.forward(x));

        var (b, c, t, f) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        x = x.transpose(1, 2).reshape(b, t, c * f);
        return _outProj.forward(x);
    }

    /// <summary>Compute output time length after subsampling.</summary>
    public static long GetOutputLength(long inputLength)
    {
        // Two 3x3 stride-2 convs without padding: out = (in - 3) / 2 + 1 = (in - 1) / 2
        var l = (inputLength - 1) / 2;
        return (l - 1) / 2;
    }
}
