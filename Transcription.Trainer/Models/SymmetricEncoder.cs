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
    private readonly int _r;
    private readonly float _eps;
    private readonly Tensor _idxI;
    private readonly Tensor _idxJ;

    public SymmetricEncoder(int r, float eps = 1e-8f) : base("SymmetricEncoder")
    {
        _r = r;
        _eps = eps;

        var idxI = new List<long>();
        var idxJ = new List<long>();
        for (int i = 0; i < r; i++)
            for (int j = i + 1; j < r; j++)
            {
                idxI.Add(i);
                idxJ.Add(j);
            }

        _idxI = tensor(idxI.ToArray(), dtype: ScalarType.Int64);
        _idxJ = tensor(idxJ.ToArray(), dtype: ScalarType.Int64);
        register_buffer("idx_i", _idxI);
        register_buffer("idx_j", _idxJ);
    }

    public override Tensor forward(Tensor zT, Tensor zDelta)
    {
        // s_ij = z_t,i * z_Δ,j + z_t,j * z_Δ,i
        var p = zT.index_select(-1, _idxI) * zDelta.index_select(-1, _idxJ)
              + zT.index_select(-1, _idxJ) * zDelta.index_select(-1, _idxI);

        var norm = p.norm(dim: -1, keepdim: true).clamp_min(_eps);
        return p / norm;
    }
}
