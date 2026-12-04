using Onnxify;
using Onnxify.TorchSharp;

namespace Transcription.Trainer.Onnxify;

/// <summary>
/// Exports SymmetricEncoder: s_ij = z_i*z'_j + z_j*z'_i, then L2-normalize.
/// Index arrays are baked as constant initializers.
/// </summary>
public static class SymmetricEncoderExporter
{
    public static IOnnxGraphEdge Export(
        OnnxGraph graph,
        IOnnxGraphEdge zT,
        IOnnxGraphEdge zDelta,
        int r,
        float eps)
    {
        var name = graph.NextName("sym_enc");
        graph.AddEdge(name);

        // Build upper-triangle index pairs
        var idxI = new List<long>();
        var idxJ = new List<long>();
        for (int i = 0; i < r; i++)
            for (int j = i + 1; j < r; j++)
            {
                idxI.Add(i);
                idxJ.Add(j);
            }

        var pairCount = idxI.Count;
        var idxIConst = graph.AddTensor<long>(
            name: $"{name}_idxI", shape: [pairCount], value: idxI.ToArray());
        var idxJConst = graph.AddTensor<long>(
            name: $"{name}_idxJ", shape: [pairCount], value: idxJ.ToArray());

        // zT[:, :, idxI] * zDelta[:, :, idxJ]
        var zT_i = graph.Gather(name: $"{name}_zT_i",
            options: new GatherInputOptions { Data = zT, Indices = idxIConst, Axis = -1 });
        var zD_j = graph.Gather(name: $"{name}_zD_j",
            options: new GatherInputOptions { Data = zDelta, Indices = idxJConst, Axis = -1 });
        var term1 = graph.Mul(name: $"{name}_term1",
            options: new MulInputOptions { A = zT_i, B = zD_j });

        // zT[:, :, idxJ] * zDelta[:, :, idxI]
        var zT_j = graph.Gather(name: $"{name}_zT_j",
            options: new GatherInputOptions { Data = zT, Indices = idxJConst, Axis = -1 });
        var zD_i = graph.Gather(name: $"{name}_zD_i",
            options: new GatherInputOptions { Data = zDelta, Indices = idxIConst, Axis = -1 });
        var term2 = graph.Mul(name: $"{name}_term2",
            options: new MulInputOptions { A = zT_j, B = zD_i });

        // p = term1 + term2
        var p = graph.Add(name: $"{name}_p",
            options: new AddInputOptions { A = term1, B = term2 });

        // L2 normalize: p / max(||p||, eps)
        var epsConst = graph.AddTensor(name: $"{name}_eps", shape: [1], value: [eps]);

        // ReduceL2 along last axis
        var norm = graph.ReduceL2(name: $"{name}_norm",
            options: new ReduceL2InputOptions
            {
                Data = p,
                Axes = graph.AddTensor<long>(name: $"{name}_norm_axes", shape: [1], value: [-1]),
                Keepdims = 1,
            });

        var normClamped = graph.Max(name: $"{name}_norm_clamped",
            options: new MaxInputOptions { Data0 = [norm, epsConst] });

        return graph.Div(name: $"{name}_out",
            options: new DivInputOptions { A = p, B = normClamped });
    }
}
