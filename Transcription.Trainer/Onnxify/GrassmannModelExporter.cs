using Onnxify;
using Onnxify.TorchSharp;
using TorchSharp.Modules;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Onnxify;

/// <summary>
/// Top-level exporter: GrassmannTranscriptionModel → ONNX.
/// Conv2dSubsampling → PosEnc → N × AblationConformerBlock → Linear → LogSoftmax → Transpose.
/// </summary>
public static class GrassmannModelExporter
{
    public static OnnxModel Export(GrassmannTranscriptionModel model, GrassmannConfig config)
    {
        var onnxModel = OnnxModel.Create(new OnnxModelCreationOptions
        {
            Opset = 18,
            IrVersion = 9,
            ProducerName = "Transcription.Onnxify",
        });

        var graph = onnxModel.Graph;

        // Input: mel spectrogram (batch, nMels, time)
        var input = graph.AddInput(
            name: "mel",
            type: OnnxTensorType.Create<float>(["batch", config.NMels, "time"]));

        // Conv2d subsampling frontend
        var frontend = GetChild<Conv2dSubsampling>(model, "_frontend");
        var x = Conv2dSubsamplingExporter.Export(frontend, graph, input,
            config.NMels, config.ConvChannels, config.DModel);

        // Positional encoding
        var posEnc = GetChild<PositionalEncoding>(model, "_posEnc");
        x = PositionalEncodingExporter.Export(posEnc, graph, x,
            config.MaxSeqLen, config.DModel);

        // N × AblationConformerBlock
        var layers = GetChild<ModuleList<AblationConformerBlock>>(model, "_layers");
        foreach (var block in layers)
            x = AblationConformerBlockExporter.Export(block, graph, x, config);

        // Output projection (linear)
        var outputProj = GetChild<Linear>(model, "_outputProj");
        x = outputProj.Export(graph, x);

        // LogSoftmax(dim=-1)
        x = graph.LogSoftmax(
            name: "log_softmax",
            options: new LogSoftmaxInputOptions { Input = x, Axis = -1 });

        // Transpose to CTC format: (B, T', vocab) → (T', B, vocab)
        x = graph.Transpose(
            name: "ctc_transpose",
            options: new TransposeInputOptions { Data = x, Perm = [1, 0, 2] });

        var outputEdge = graph.AddEdge("output");
        graph.Identity(
            name: "output_identity",
            options: new IdentityInputOutputOptions { Input = x, Output = outputEdge });

        graph.AddOutput(
            name: "output",
            type: OnnxTensorType.Create<float>(["time_sub", "batch", config.VocabSize]));

        return onnxModel;
    }

    /// <summary>Exports and saves to a file in one call.</summary>
    public static void ExportToFile(GrassmannTranscriptionModel model, GrassmannConfig config, string path)
    {
        var onnxModel = Export(model, config);
        onnxModel.Save(path, overwrite: true);
    }

    /// <summary>Exports and returns the ONNX bytes.</summary>
    public static byte[] ExportToBytes(GrassmannTranscriptionModel model, GrassmannConfig config)
    {
        var onnxModel = Export(model, config);
        using var ms = new MemoryStream();
        onnxModel.Save(ms);
        return ms.ToArray();
    }

    private static T GetChild<T>(TorchSharp.torch.nn.Module module, string fieldName) where T : TorchSharp.torch.nn.Module
    {
        var field = module.GetType().GetField(fieldName,
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException($"Field {fieldName} not found on {module.GetType().Name}");
        return (T)(field.GetValue(module) ?? throw new InvalidOperationException($"Field {fieldName} is null"));
    }
}
