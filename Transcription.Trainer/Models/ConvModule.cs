using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;

namespace Transcription.Trainer.Models;

/// <summary>
/// Conformer ConvModule: LN → PW1(GLU) → DW Conv → BN → SiLU → PW2 → Dropout
/// </summary>
public class ConvModule : Module<Tensor, Tensor>
{
    private readonly LayerNorm _ln;
    private readonly Conv1d _pw1;
    private readonly Conv1d _dw;
    private readonly BatchNorm1d _bn;
    private readonly Conv1d _pw2;
    private readonly Dropout _drop;

    public ConvModule(int dModel, int kernelSize = 31, float dropout = 0.1f) : base("ConvModule")
    {
        _ln = LayerNorm(dModel);
        _pw1 = Conv1d(dModel, 2 * dModel, kernel_size: 1);
        _dw = Conv1d(dModel, dModel, kernel_size: kernelSize,
            padding: kernelSize / 2, groups: dModel);
        _bn = BatchNorm1d(dModel);
        _pw2 = Conv1d(dModel, dModel, kernel_size: 1);
        _drop = Dropout(dropout);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        // (B, T, D) → LN → transpose for Conv1d
        var y = _ln.forward(x).transpose(1, 2); // (B, D, T)

        // Pointwise expansion + GLU gate
        y = glu(_pw1.forward(y), dim: 1); // (B, D, T)

        // Depthwise conv + BatchNorm + SiLU
        y = silu(_bn.forward(_dw.forward(y))); // (B, D, T)

        // Pointwise projection + dropout
        y = _drop.forward(_pw2.forward(y)); // (B, D, T)

        return y.transpose(1, 2); // (B, T, D)
    }
}
