using Onnxify;
using Onnxify.TorchSharp;
using TorchSharp.Modules;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Onnxify;

/// <summary>
/// Exports AblationMixer: wRed → windowed symmetric products → wPlu.
/// Each window offset is unrolled as explicit Slice+Pad+Mul+Add nodes.
/// </summary>
public static class AblationMixerExporter
{
    public static IOnnxGraphEdge Export(
        AblationMixer module,
        OnnxGraph graph,
        IOnnxGraphEdge input,
        int[] offsets,
        bool twoSided,
        int rReduced,
        float eps)
    {
        var name = graph.NextName("ablation_mixer");
        graph.AddEdge(name);

        // wRed: Linear projection to reduced dim
        var wRed = GetChild<Linear>(module, "_wRed");
        var z = wRed.Export(graph, input);

        // partner = zeros_like(z), count = zeros(1, L, 1) — built up per offset
        // We accumulate via Add nodes; start with zero tensors via Mul-by-0
        var zeroScale = graph.AddTensor(name: $"{name}_zero", shape: [1], value: [0f]);
        var partner = graph.Mul(name: $"{name}_partner_init",
            options: new MulInputOptions { A = z, B = zeroScale });

        // count starts at zero — we'll track offsets that contribute at each position
        var oneConst = graph.AddTensor(name: $"{name}_one", shape: [1], value: [1f]);
        var count = graph.Mul(name: $"{name}_count_init",
            options: new MulInputOptions { A = z, B = zeroScale });
        // Reduce count to (B, L, 1) shape by slicing last dim
        count = graph.ReduceSum(name: $"{name}_count_init_reduce",
            options: new ReduceSumInputOptions
            {
                Data = count,
                Axes = graph.AddTensor<long>(name: $"{name}_count_axes", shape: [1], value: [-1]),
                Keepdims = 1,
            });

        var seqAxis = graph.AddTensor<long>(name: $"{name}_seq_axis", shape: [1], value: [1]);

        for (int i = 0; i < offsets.Length; i++)
        {
            var delta = offsets[i];
            var offsetName = $"{name}_off{delta}";

            // earlier = z[:, :L-delta, :], later = z[:, delta:, :]
            var earlierEnd = graph.AddTensor<long>(name: $"{offsetName}_early_end", shape: [1], value: [-delta]);
            var earlierStart = graph.AddTensor<long>(name: $"{offsetName}_early_start", shape: [1], value: [0]);
            var laterStart = graph.AddTensor<long>(name: $"{offsetName}_later_start", shape: [1], value: [delta]);
            var maxEnd = graph.AddTensor<long>(name: $"{offsetName}_max_end", shape: [1], value: [long.MaxValue]);

            var earlier = graph.Slice(name: $"{offsetName}_earlier",
                options: new SliceInputOptions { Data = z, Starts = earlierStart, Ends = earlierEnd, Axes = seqAxis });
            var later = graph.Slice(name: $"{offsetName}_later",
                options: new SliceInputOptions { Data = z, Starts = laterStart, Ends = maxEnd, Axes = seqAxis });

            // w = 1 / max(sqrt(max(SymNormSq(earlier, later), 0)), eps)
            var w = ExportSymmetricWeight(graph, earlier, later, eps, offsetName);

            // weighted = w * earlier, pad to full length at positions [delta:]
            var wEarlier = graph.Mul(name: $"{offsetName}_w_earlier",
                options: new MulInputOptions { A = w, B = earlier });

            // Pad front with delta zeros to align to partner[:, delta:, :]
            var padFront = graph.Pad(name: $"{offsetName}_pad_front",
                options: new PadInputOptions
                {
                    Data = wEarlier,
                    Pads = graph.AddTensor<long>(name: $"{offsetName}_pad_f",
                        shape: [6], value: [0, delta, 0, 0, 0, 0]),
                });

            partner = graph.Add(name: $"{offsetName}_partner_add",
                options: new AddInputOptions { A = partner, B = padFront });

            // Count: add 1 at positions [delta:]
            var onesSlice = graph.Expand(name: $"{offsetName}_ones_later",
                options: new ExpandInputOptions
                {
                    Input = oneConst,
                    Shape = graph.Shape(name: $"{offsetName}_later_shape",
                        options: new ShapeInputOptions { Data = later }),
                });
            var onesReduced = graph.ReduceSum(name: $"{offsetName}_ones_reduced",
                options: new ReduceSumInputOptions
                {
                    Data = onesSlice,
                    Axes = graph.AddTensor<long>(name: $"{offsetName}_ones_axes", shape: [1], value: [-1]),
                    Keepdims = 1,
                });
            var onesPadded = graph.Pad(name: $"{offsetName}_ones_pad",
                options: new PadInputOptions
                {
                    Data = onesReduced,
                    Pads = graph.AddTensor<long>(name: $"{offsetName}_ones_pad_v",
                        shape: [6], value: [0, delta, 0, 0, 0, 0]),
                });
            count = graph.Add(name: $"{offsetName}_count_add",
                options: new AddInputOptions { A = count, B = onesPadded });

            if (twoSided)
            {
                // partner[:, :L-delta, :] += w * later
                var wLater = graph.Mul(name: $"{offsetName}_w_later",
                    options: new MulInputOptions { A = w, B = later });

                // Pad back with delta zeros
                var padBack = graph.Pad(name: $"{offsetName}_pad_back",
                    options: new PadInputOptions
                    {
                        Data = wLater,
                        Pads = graph.AddTensor<long>(name: $"{offsetName}_pad_b",
                            shape: [6], value: [0, 0, 0, 0, delta, 0]),
                    });

                partner = graph.Add(name: $"{offsetName}_partner_add_tw",
                    options: new AddInputOptions { A = partner, B = padBack });

                // Count at [:L-delta]
                var onesEarlier = graph.Expand(name: $"{offsetName}_ones_earlier",
                    options: new ExpandInputOptions
                    {
                        Input = oneConst,
                        Shape = graph.Shape(name: $"{offsetName}_earlier_shape",
                            options: new ShapeInputOptions { Data = earlier }),
                    });
                var onesEarlierReduced = graph.ReduceSum(name: $"{offsetName}_ones_e_reduced",
                    options: new ReduceSumInputOptions
                    {
                        Data = onesEarlier,
                        Axes = graph.AddTensor<long>(name: $"{offsetName}_ones_e_axes", shape: [1], value: [-1]),
                        Keepdims = 1,
                    });
                var onesBackPadded = graph.Pad(name: $"{offsetName}_ones_back_pad",
                    options: new PadInputOptions
                    {
                        Data = onesEarlierReduced,
                        Pads = graph.AddTensor<long>(name: $"{offsetName}_ones_bpad_v",
                            shape: [6], value: [0, 0, 0, 0, delta, 0]),
                    });
                count = graph.Add(name: $"{offsetName}_count_add_tw",
                    options: new AddInputOptions { A = count, B = onesBackPadded });
            }
        }

        // count = max(count, 1)
        var countClamped = graph.Max(name: $"{name}_count_clamp",
            options: new MaxInputOptions { Data0 = [count, oneConst] });

        // avgPartner = partner / count
        var avgPartner = graph.Div(name: $"{name}_avg_partner",
            options: new DivInputOptions { A = partner, B = countClamped });

        // SymmetricEncoder
        var pFinal = SymmetricEncoderExporter.Export(graph, z, avgPartner, rReduced, eps);

        // wPlu: project back
        var wPlu = GetChild<Linear>(module, "_wPlu");
        return wPlu.Export(graph, pFinal);
    }

    /// <summary>w = 1/max(sqrt(max(|a|²|b|² + (a·b)² - 2·Σ(aᵢ²bᵢ²), 0)), eps)</summary>
    private static IOnnxGraphEdge ExportSymmetricWeight(
        OnnxGraph graph, IOnnxGraphEdge a, IOnnxGraphEdge b, float eps, string prefix)
    {
        var n = $"{prefix}_symw";

        // a² and b²
        var aSq = graph.Mul(name: $"{n}_aSq", options: new MulInputOptions { A = a, B = a });
        var bSq = graph.Mul(name: $"{n}_bSq", options: new MulInputOptions { A = b, B = b });

        // |a|² = sum(a², dim=-1, keepdim=True)
        var keepAxes = graph.AddTensor<long>(name: $"{n}_axes", shape: [1], value: [-1]);
        var aa = graph.ReduceSum(name: $"{n}_aa",
            options: new ReduceSumInputOptions { Data = aSq, Axes = keepAxes, Keepdims = 1 });
        var bb = graph.ReduceSum(name: $"{n}_bb",
            options: new ReduceSumInputOptions { Data = bSq, Axes = keepAxes, Keepdims = 1 });

        // (a·b) = sum(a*b, dim=-1, keepdim=True)
        var ab_elem = graph.Mul(name: $"{n}_ab_elem", options: new MulInputOptions { A = a, B = b });
        var ab = graph.ReduceSum(name: $"{n}_ab",
            options: new ReduceSumInputOptions { Data = ab_elem, Axes = keepAxes, Keepdims = 1 });

        // |a|²|b|²
        var aabb = graph.Mul(name: $"{n}_aabb", options: new MulInputOptions { A = aa, B = bb });

        // (a·b)²
        var abSq = graph.Mul(name: $"{n}_abSq", options: new MulInputOptions { A = ab, B = ab });

        // Σ(aᵢ²·bᵢ²)
        var a2b2 = graph.Mul(name: $"{n}_a2b2", options: new MulInputOptions { A = aSq, B = bSq });
        var sumA2B2 = graph.ReduceSum(name: $"{n}_sumA2B2",
            options: new ReduceSumInputOptions { Data = a2b2, Axes = keepAxes, Keepdims = 1 });

        // |a|²|b|² + (a·b)²
        var sum1 = graph.Add(name: $"{n}_sum1", options: new AddInputOptions { A = aabb, B = abSq });

        // - 2·Σ(aᵢ²·bᵢ²)
        var twoConst = graph.AddTensor(name: $"{n}_two", shape: [1], value: [2f]);
        var scaled = graph.Mul(name: $"{n}_scaled", options: new MulInputOptions { A = sumA2B2, B = twoConst });
        var normSq = graph.Sub(name: $"{n}_normSq", options: new SubInputOptions { A = sum1, B = scaled });

        // max(normSq, 0)
        var zeroConst = graph.AddTensor(name: $"{n}_zero", shape: [1], value: [0f]);
        var clamped = graph.Max(name: $"{n}_clamp", options: new MaxInputOptions { Data0 = [normSq, zeroConst] });

        // sqrt
        var sqrtVal = graph.Sqrt(name: $"{n}_sqrt", options: new SqrtInputOptions { X = clamped });

        // max(sqrt, eps)
        var epsConst = graph.AddTensor(name: $"{n}_eps", shape: [1], value: [eps]);
        var clampedEps = graph.Max(name: $"{n}_clamp_eps", options: new MaxInputOptions { Data0 = [sqrtVal, epsConst] });

        // 1 / result
        return graph.Reciprocal(name: $"{n}_recip", options: new ReciprocalInputOptions { X = clampedEps });
    }

    private static T GetChild<T>(TorchSharp.torch.nn.Module module, string fieldName) where T : TorchSharp.torch.nn.Module
    {
        var field = module.GetType().GetField(fieldName,
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException($"Field {fieldName} not found on {module.GetType().Name}");
        return (T)(field.GetValue(module) ?? throw new InvalidOperationException($"Field {fieldName} is null"));
    }
}
