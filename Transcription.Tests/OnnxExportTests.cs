using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using TorchSharp;
using Transcription.Trainer.Models;
using Transcription.Trainer.Onnxify;
using Xunit;
using Xunit.Abstractions;

namespace Transcription.Tests;

public class OnnxExportTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly GrassmannConfig _config = new();
    private readonly string _onnxPath;

    public OnnxExportTests(ITestOutputHelper output)
    {
        _out = output;
        _onnxPath = Path.Combine(Path.GetTempPath(), $"grassmann-test-{Guid.NewGuid():N}.onnx");
    }

    public void Dispose()
    {
        if (File.Exists(_onnxPath))
            File.Delete(_onnxPath);
    }

    [Fact]
    public void Export_ProducesValidOnnxFile()
    {
        var model = CreateModel();
        GrassmannModelExporter.ExportToFile(model, _config, _onnxPath);

        Assert.True(File.Exists(_onnxPath));
        var fileSize = new FileInfo(_onnxPath).Length;
        _out.WriteLine($"ONNX file size: {fileSize / 1024.0 / 1024.0:F1} MB");
        Assert.True(fileSize > 1_000_000, "ONNX file should be > 1MB");
    }

    [Fact]
    public void Export_LoadsInOnnxRuntime()
    {
        var model = CreateModel();
        GrassmannModelExporter.ExportToFile(model, _config, _onnxPath);

        using var session = new InferenceSession(_onnxPath);

        _out.WriteLine($"Inputs: {string.Join(", ", session.InputMetadata.Select(x => $"{x.Key} [{string.Join(",", x.Value.Dimensions)}]"))}");
        _out.WriteLine($"Outputs: {string.Join(", ", session.OutputMetadata.Select(x => $"{x.Key} [{string.Join(",", x.Value.Dimensions)}]"))}");

        Assert.Single(session.InputMetadata);
        Assert.Single(session.OutputMetadata);
        Assert.Contains("mel", session.InputMetadata.Keys);
    }

    [Fact]
    public void Export_InferenceProducesCorrectShape()
    {
        var model = CreateModel();
        GrassmannModelExporter.ExportToFile(model, _config, _onnxPath);

        using var session = new InferenceSession(_onnxPath);

        // 1 second of audio → ~100 mel frames
        int numFrames = 100;
        var melData = new float[1 * _config.NMels * numFrames];
        var rng = new Random(42);
        for (int i = 0; i < melData.Length; i++)
            melData[i] = (float)(rng.NextDouble() * 2 - 1);

        var inputTensor = new DenseTensor<float>(melData, [1, _config.NMels, numFrames]);
        var inputs = new[] { NamedOnnxValue.CreateFromTensor("mel", inputTensor) };

        using var results = session.Run(inputs);
        var output = results.First();
        var outputTensor = output.AsTensor<float>();

        _out.WriteLine($"Output shape: [{string.Join(", ", outputTensor.Dimensions.ToArray())}]");

        // Output: (T', B, vocab_size) in CTC format
        Assert.Equal(3, outputTensor.Dimensions.Length);
        Assert.Equal(1, outputTensor.Dimensions[1]); // batch=1
        Assert.Equal(_config.VocabSize, outputTensor.Dimensions[2]); // vocab=29
        Assert.True(outputTensor.Dimensions[0] > 0, "Should have > 0 output frames");
    }

    [Fact]
    public void Export_OnnxMatchesTorchSharpOutput()
    {
        var model = CreateModel();
        model.eval();

        int numFrames = 100;
        var melData = new float[_config.NMels * numFrames];
        var rng = new Random(42);
        for (int i = 0; i < melData.Length; i++)
            melData[i] = (float)(rng.NextDouble() * 2 - 1);

        // TorchSharp inference
        using var torchInput = torch.tensor(melData, [1, _config.NMels, numFrames]);
        torch.Tensor torchOutput;
        using (torch.no_grad())
            torchOutput = model.forward(torchInput);

        var torchShape = torchOutput.shape;
        _out.WriteLine($"TorchSharp output shape: [{string.Join(", ", torchShape)}]");

        // ONNX export + inference
        GrassmannModelExporter.ExportToFile(model, _config, _onnxPath);
        using var session = new InferenceSession(_onnxPath);

        var inputTensor = new DenseTensor<float>(melData, [1, _config.NMels, numFrames]);
        var inputs = new[] { NamedOnnxValue.CreateFromTensor("mel", inputTensor) };

        using var results = session.Run(inputs);
        var onnxOutput = results.First().AsTensor<float>();

        _out.WriteLine($"ONNX output shape: [{string.Join(", ", onnxOutput.Dimensions.ToArray())}]");

        // Shapes must match
        Assert.Equal(torchShape.Length, onnxOutput.Dimensions.Length);
        for (int i = 0; i < torchShape.Length; i++)
            Assert.Equal(torchShape[i], onnxOutput.Dimensions[i]);

        // Values should be close (atol=1e-4 for float32 accumulated error)
        var torchData = torchOutput.data<float>().ToArray();
        var onnxData = onnxOutput.ToArray();

        double maxDiff = 0;
        double sumDiff = 0;
        for (int i = 0; i < torchData.Length; i++)
        {
            var diff = Math.Abs(torchData[i] - onnxData[i]);
            maxDiff = Math.Max(maxDiff, diff);
            sumDiff += diff;
        }

        _out.WriteLine($"Max diff: {maxDiff:E3}, Mean diff: {sumDiff / torchData.Length:E3}");
        Assert.True(maxDiff < 0.01, $"Max diff {maxDiff:E3} exceeds tolerance 0.01");
    }

    [Fact]
    public void Export_CtcDecodeProducesSameTokens()
    {
        var model = CreateModel();
        model.eval();

        int numFrames = 100;
        var melData = new float[_config.NMels * numFrames];
        var rng = new Random(42);
        for (int i = 0; i < melData.Length; i++)
            melData[i] = (float)(rng.NextDouble() * 2 - 1);

        // TorchSharp
        using var torchInput = torch.tensor(melData, [1, _config.NMels, numFrames]);
        torch.Tensor torchOutput;
        using (torch.no_grad())
            torchOutput = model.forward(torchInput);

        var torchText = CtcDecode(torchOutput.data<float>().ToArray(),
            (int)torchOutput.shape[0], (int)torchOutput.shape[2]);

        // ONNX
        GrassmannModelExporter.ExportToFile(model, _config, _onnxPath);
        using var session = new InferenceSession(_onnxPath);

        var inputTensor = new DenseTensor<float>(melData, [1, _config.NMels, numFrames]);
        using var results = session.Run([NamedOnnxValue.CreateFromTensor("mel", inputTensor)]);
        var onnxOutput = results.First().AsTensor<float>();

        var onnxText = CtcDecode(onnxOutput.ToArray(),
            onnxOutput.Dimensions[0], onnxOutput.Dimensions[2]);

        _out.WriteLine($"TorchSharp CTC: \"{torchText}\"");
        _out.WriteLine($"ONNX CTC:       \"{onnxText}\"");

        Assert.Equal(torchText, onnxText);
    }

    private GrassmannTranscriptionModel CreateModel()
    {
        var model = new GrassmannTranscriptionModel(_config);
        model.eval();
        return model;
    }

    // Vocab: index 0 = blank (CTC), 1-26 = a-z, 27 = space, 28 = apostrophe
    private const string Vocab = "\0abcdefghijklmnopqrstuvwxyz '";

    private static string CtcDecode(float[] logits, int numFrames, int vocabSize)
    {
        var chars = new List<char>();
        int prev = -1;
        for (int t = 0; t < numFrames; t++)
        {
            int maxIdx = 0;
            float maxVal = float.NegativeInfinity;
            for (int v = 0; v < vocabSize; v++)
            {
                // CTC output: (T', B=1, vocab) — index = t * 1 * vocab + 0 * vocab + v
                float val = logits[t * vocabSize + v];
                if (val > maxVal) { maxVal = val; maxIdx = v; }
            }
            if (maxIdx != 0 && maxIdx != prev)
                chars.Add(maxIdx < Vocab.Length ? Vocab[maxIdx] : '?');
            prev = maxIdx;
        }
        return new string(chars.ToArray());
    }
}
