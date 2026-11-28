using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Transcription.Trainer.Models;

/// <summary>
/// Symmetric products for pairs of reduced vectors: s_ij = z_i*z'_j + z_j*z'_i
/// </summary>
public class SymmetricEncoder : Module<Tensor, Tensor, Tensor>
{
    private readonly float _eps;
    private readonly long[] _idxIData;
    private readonly long[] _idxJData;

    public SymmetricEncoder(int r, float eps = 1e-8f) : base("SymmetricEncoder")
    {
        _eps = eps;

        var idxI = new List<long>();
        var idxJ = new List<long>();
        for (int i = 0; i < r; i++)
            for (int j = i + 1; j < r; j++)
            {
                idxI.Add(i);
                idxJ.Add(j);
            }

        _idxIData = idxI.ToArray();
        _idxJData = idxJ.ToArray();
    }

    public override Tensor forward(Tensor zT, Tensor zDelta)
    {
        using var idxI = from_array(_idxIData).to(zT.device);
        using var idxJ = from_array(_idxJData).to(zT.device);

        var p = zT.index_select(-1, idxI) * zDelta.index_select(-1, idxJ)
              + zT.index_select(-1, idxJ) * zDelta.index_select(-1, idxI);

        var norm = p.norm(dim: -1, keepdim: true).clamp_min(_eps);
        return p / norm;
    }
}
