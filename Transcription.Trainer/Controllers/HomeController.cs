using System.Diagnostics;
using Azure.Identity;
using Azure.ResourceManager;
using Azure.ResourceManager.AppContainers;
using Azure.ResourceManager.AppContainers.Models;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;
using Transcription.Trainer.Onnxify;

namespace Transcription.Trainer.Controllers;

public class HomeController : Controller
{
    private readonly MelShardsContext _db;
    private readonly IConfiguration _config;
    private readonly ArmClient _arm;

    public HomeController(MelShardsContext db, IConfiguration config, ArmClient arm)
    {
        _db = db;
        _config = config;
        _arm = arm;
    }

    public async Task<IActionResult> Index()
    {
        var run = await _db.TrainingRuns
            .OrderByDescending(r => r.StartedAt)
            .FirstOrDefaultAsync();

        ViewBag.RunId = run?.Id;
        ViewBag.RunName = run?.RunName;
        ViewBag.Status = run?.Status ?? "no runs";
        ViewBag.CurrentEpoch = run?.CurrentEpoch ?? 0;
        ViewBag.BestLoss = run?.BestLoss?.ToString("F4") ?? "—";
        ViewBag.TotalSamples = await _db.Samples.CountAsync(s => s.Trainable);

        return View();
    }

    [HttpGet("/api/training/checkpoints/{runId}")]
    public async Task<IActionResult> GetCheckpoints(Guid runId)
    {
        var checkpoints = await _db.Checkpoints
            .Where(c => c.TrainingRunId == runId)
            .OrderBy(c => c.Epoch)
            .Select(c => new
            {
                c.Id,
                c.Epoch,
                c.TrainLoss,
                c.ValLoss,
                c.LearningRate,
                c.BatchesTrained,
                c.SamplesTrained,
                c.IsBest,
                c.CreatedAt,
            })
            .ToListAsync();

        return Json(checkpoints);
    }

    [HttpGet("/api/training/batch-losses/{runId}")]
    public async Task<IActionResult> GetBatchLosses(Guid runId, [FromQuery] long? afterId = null)
    {
        var query = _db.BatchLosses
            .Where(b => b.TrainingRunId == runId);

        if (afterId.HasValue)
            query = query.Where(b => b.Id > afterId.Value);

        var losses = await query
            .OrderBy(b => b.Id)
            .Select(b => new { b.Id, b.Epoch, b.Batch, b.Loss, b.LearningRate, b.Timestamp })
            .ToListAsync();

        return Json(losses);
    }

    [HttpGet("/api/training/runs")]
    public async Task<IActionResult> GetRuns()
    {
        var runs = await _db.TrainingRuns
            .OrderByDescending(r => r.StartedAt)
            .Select(r => new
            {
                r.Id,
                r.RunName,
                r.Status,
                r.CurrentEpoch,
                r.BestLoss,
                r.StartedAt,
                r.CompletedAt,
                Checkpoints = r.Checkpoints.Count,
            })
            .ToListAsync();

        return Json(runs);
    }

    [HttpPost("/api/training/start")]
    public async Task<IActionResult> StartTrainingJob([FromBody] TrainingStartRequest? request)
    {
        try
        {
            var job = await GetJobResourceAsync();

            // Stop any running executions before starting a new one
            var stopped = new List<string>();
            var stillRunning = new List<Guid>();
            await foreach (var exec in job.GetContainerAppJobExecutions())
            {
                if (exec.Data.Status?.ToString() is "Running" or "Processing" or "Unknown")
                {
                    try
                    {
                        await exec.StopExecutionJobAsync(Azure.WaitUntil.Started);
                        stopped.Add(exec.Data.Name);
                    }
                    catch
                    {
                        if (GetRunId(exec.Data) is { } failedRunId) stillRunning.Add(failedRunId);
                    }
                }
            }
            await MarkStaleRunsStoppedAsync(stillRunning);

            // Build execution template — always override to set FreshStart
            var jobData = (await job.GetAsync()).Value.Data;
            var baseContainer = jobData.Template.Containers[0];
            var container = new JobExecutionContainer { Name = "trainer-worker", Image = baseContainer.Image };
            foreach (var env in baseContainer.Env)
                container.Env.Add(new ContainerAppEnvironmentVariable { Name = env.Name, Value = env.Value });
            if (baseContainer.Resources is not null)
                container.Resources = new AppContainerResources
                {
                    Cpu = baseContainer.Resources.Cpu,
                    Memory = baseContainer.Resources.Memory,
                };
            if (request is not null)
            {
                if (request.BatchSize > 0)
                    container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__BatchSize", Value = request.BatchSize.ToString() });
                if (request.LearningRate > 0)
                    container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__LearningRate", Value = request.LearningRate.ToString() });
                if (request.Epochs > 0)
                    container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__Epochs", Value = request.Epochs.ToString() });
                if (!string.IsNullOrWhiteSpace(request.Dataset))
                    container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__Dataset", Value = request.Dataset });
            }
            container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__FreshStart", Value = "true" });
            var template = new ContainerAppJobExecutionTemplate();
            template.Containers.Add(container);

            var operation = await job.StartAsync(Azure.WaitUntil.Started, template);
            var stoppedMsg = stopped.Count > 0 ? $" (stopped {string.Join(", ", stopped)})" : "";
            return Ok(new { message = $"Training job started{stoppedMsg}", hasCompleted = operation.HasCompleted });
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { error = ex.Message });
        }
    }

    public record TrainingStartRequest(int BatchSize = 0, float LearningRate = 0, int Epochs = 0, string? Dataset = null);

    [HttpPost("/api/training/branch")]
    public async Task<IActionResult> BranchFromCheckpoint([FromBody] BranchRequest request)
    {
        try
        {
            var checkpoint = await _db.Checkpoints.FindAsync(request.CheckpointId);
            if (checkpoint is null)
                return NotFound(new { error = $"Checkpoint {request.CheckpointId} not found" });

            var run = new TrainingRun
            {
                RunName = $"branch-cp{request.CheckpointId}-{DateTime.UtcNow:yyyyMMdd-HHmmss}",
                Status = "pending",
            };
            _db.TrainingRuns.Add(run);
            await _db.SaveChangesAsync();

            var job = await GetJobResourceAsync();

            var stopped = new List<string>();
            var stillRunning = new List<Guid> { run.Id };
            await foreach (var exec in job.GetContainerAppJobExecutions())
            {
                if (exec.Data.Status?.ToString() is "Running" or "Processing" or "Unknown")
                {
                    try { await exec.StopExecutionJobAsync(Azure.WaitUntil.Started); stopped.Add(exec.Data.Name); }
                    catch
                    {
                        if (GetRunId(exec.Data) is { } failedRunId) stillRunning.Add(failedRunId);
                    }
                }
            }
            await MarkStaleRunsStoppedAsync(stillRunning);

            var jobData = (await job.GetAsync()).Value.Data;
            var baseContainer = jobData.Template.Containers[0];
            var container = new JobExecutionContainer { Name = "trainer-worker", Image = baseContainer.Image };
            foreach (var env in baseContainer.Env)
                container.Env.Add(new ContainerAppEnvironmentVariable { Name = env.Name, Value = env.Value });
            if (baseContainer.Resources is not null)
                container.Resources = new AppContainerResources
                {
                    Cpu = baseContainer.Resources.Cpu,
                    Memory = baseContainer.Resources.Memory,
                };

            container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__CorrelationId", Value = run.Id.ToString() });
            container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__ResumeCheckpointId", Value = request.CheckpointId.ToString() });
            container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__StartEpoch", Value = (checkpoint.Epoch + 1).ToString() });
            if (request.BatchSize > 0)
                container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__BatchSize", Value = request.BatchSize.ToString() });
            if (request.LearningRate > 0)
                container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__LearningRate", Value = request.LearningRate.ToString() });
            if (request.Epochs > 0)
                container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__Epochs", Value = request.Epochs.ToString() });
            if (!string.IsNullOrEmpty(request.Dataset))
                container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__Dataset", Value = request.Dataset });

            var template = new ContainerAppJobExecutionTemplate();
            template.Containers.Add(container);
            var operation = await job.StartAsync(Azure.WaitUntil.Started, template);

            var stoppedMsg = stopped.Count > 0 ? $" (stopped {string.Join(", ", stopped)})" : "";
            return Ok(new { message = $"Branched from checkpoint {request.CheckpointId} (epoch {checkpoint.Epoch}, loss {checkpoint.TrainLoss:F4}){stoppedMsg}", runId = run.Id });
        }
        catch (Exception ex)
        {
            var msg = ex.InnerException?.Message ?? ex.Message;
            return StatusCode(500, new { error = msg });
        }
    }

    public record BranchRequest(int CheckpointId, int BatchSize = 0, float LearningRate = 0, int Epochs = 0, string? Dataset = null);

    [HttpGet("/api/training/datasets")]
    public async Task<IActionResult> GetDatasets()
    {
        var datasets = await _db.Samples
            .Where(s => s.Trainable && s.Dataset != null)
            .Select(s => s.Dataset!)
            .Distinct()
            .OrderBy(d => d)
            .ToListAsync();
        return Json(datasets);
    }

    [HttpPost("/api/training/stop/{executionName}")]
    public async Task<IActionResult> StopTrainingJob(string executionName)
    {
        try
        {
            var job = await GetJobResourceAsync();
            var execution = (await job.GetContainerAppJobExecutionAsync(executionName)).Value;
            await execution.StopExecutionJobAsync(Azure.WaitUntil.Started);
            if (GetRunId(execution.Data) is { } runId)
                await _db.TrainingRuns
                    .Where(r => r.Id == runId && r.Status == "running")
                    .ExecuteUpdateAsync(s => s.SetProperty(r => r.Status, "stopped"));
            return Ok(new { message = $"Stopped {executionName}" });
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { error = ex.Message });
        }
    }

    [HttpGet("/api/training/job-status")]
    public async Task<IActionResult> GetJobStatus()
    {
        try
        {
            var job = await GetJobResourceAsync();
            var executions = new List<object>();
            await foreach (var exec in job.GetContainerAppJobExecutions())
            {
                var runIdStr = exec.Data.Template?.Containers?.FirstOrDefault()?.Env
                    ?.FirstOrDefault(e => e.Name == "Training__CorrelationId")?.Value;
                executions.Add(new
                {
                    name = exec.Data.Name,
                    status = exec.Data.Status?.ToString(),
                    startTime = exec.Data.StartOn,
                    endTime = exec.Data.EndOn,
                    runId = runIdStr,
                });
                if (executions.Count >= 10) break;
            }
            return Json(executions);
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { error = ex.Message });
        }
    }

    private static Guid? GetRunId(ContainerAppJobExecutionData data) =>
        Guid.TryParse(data.Template?.Containers?.FirstOrDefault()?.Env
            ?.FirstOrDefault(e => e.Name == "Training__CorrelationId")?.Value, out var id) ? id : null;

    private async Task MarkStaleRunsStoppedAsync(IReadOnlyCollection<Guid> keepRunning)
    {
        await _db.TrainingRuns
            .Where(r => r.Status == "running" && !keepRunning.Contains(r.Id))
            .ExecuteUpdateAsync(s => s.SetProperty(r => r.Status, "stopped"));
    }

    private async Task<ContainerAppJobResource> GetJobResourceAsync()
    {
        var subId = _config["Azure:SubscriptionId"] ?? throw new InvalidOperationException("Azure:SubscriptionId not configured");
        var rg = _config["Azure:ResourceGroup"] ?? "rg-transcription-trainer";
        var jobName = _config["Azure:WorkerJobName"] ?? "trainer-worker";

        var sub = _arm.GetSubscriptionResource(new Azure.Core.ResourceIdentifier($"/subscriptions/{subId}"));
        var rgResource = (await sub.GetResourceGroupAsync(rg)).Value;
        return (await rgResource.GetContainerAppJobAsync(jobName)).Value;
    }

    [HttpGet("/api/training/logs/{executionName?}")]
    public async Task<IActionResult> GetLogs(string? executionName = null)
    {
        try
        {
            Guid? runId = null;
            if (executionName is not null)
            {
                var job = await GetJobResourceAsync();
                var execution = (await job.GetContainerAppJobExecutionAsync(executionName)).Value;
                runId = GetRunId(execution.Data);
            }
            else
            {
                runId = await _db.TrainingRuns.OrderByDescending(r => r.StartedAt).Select(r => (Guid?)r.Id).FirstOrDefaultAsync();
            }

            if (runId is null)
                return Json(new { lines = Array.Empty<string>() });

            var logs = await _db.TrainingLogs
                .Where(l => l.TrainingRunId == runId)
                .OrderByDescending(l => l.Id)
                .Take(100)
                .Select(l => new { l.Timestamp, l.Level, l.Message })
                .ToListAsync();
            return Json(logs);
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { error = ex.Message });
        }
    }

    [HttpGet("/api/training/logs/stream")]
    public async Task GetLogStream([FromQuery] Guid? runId = null)
    {
        Response.ContentType = "text/event-stream";

        try
        {
            // Resolve runId: use provided, or default to latest
            if (runId is null)
            {
                await using var initScope = HttpContext.RequestServices.CreateAsyncScope();
                var initDb = initScope.ServiceProvider.GetRequiredService<MelShardsContext>();
                runId = await initDb.TrainingRuns
                    .OrderByDescending(r => r.StartedAt)
                    .Select(r => (Guid?)r.Id)
                    .FirstOrDefaultAsync(HttpContext.RequestAborted);
            }

            if (runId is null) return;

            long lastLogId = 0;

            while (!HttpContext.RequestAborted.IsCancellationRequested)
            {
                await using var scope = HttpContext.RequestServices.CreateAsyncScope();
                var db = scope.ServiceProvider.GetRequiredService<MelShardsContext>();

                var logs = await db.TrainingLogs
                    .Where(l => l.TrainingRunId == runId && l.Id > lastLogId)
                    .OrderBy(l => l.Id)
                    .Take(100)
                    .Select(l => new { l.Id, l.Timestamp, l.Level, l.Message })
                    .ToListAsync(HttpContext.RequestAborted);

                foreach (var log in logs)
                {
                    lastLogId = log.Id;
                    var color = log.Level == "Warning" ? "warning" : log.Level == "Error" ? "error" : "info";
                    var msg = $"data: {{\"time\":\"{log.Timestamp:HH:mm:ss}\",\"level\":\"{color}\",\"msg\":\"{EscapeJson(log.Message)}\"}}\n\n";
                    await Response.WriteAsync(msg, HttpContext.RequestAborted);
                    await Response.Body.FlushAsync(HttpContext.RequestAborted);
                }

                await Task.Delay(1000, HttpContext.RequestAborted);
            }
        }
        catch (OperationCanceledException) { }
    }

    private static string EscapeJson(string s) =>
        s.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n").Replace("\r", "");

    [HttpGet("/api/training/latest-run")]
    public async Task<IActionResult> GetLatestRun()
    {
        var run = await _db.TrainingRuns
            .OrderByDescending(r => r.StartedAt)
            .Select(r => new
            {
                r.Id,
                r.RunName,
                r.Status,
                r.CurrentEpoch,
                r.CurrentBatch,
                r.TotalBatches,
                r.CurrentLoss,
                r.BestLoss,
                r.StartedAt,
                r.MetricsJson,
            })
            .FirstOrDefaultAsync();

        return Json(run);
    }

    public IActionResult Validate([FromQuery] int? checkpointId = null)
    {
        ViewBag.CheckpointId = checkpointId;
        return View();
    }

    [HttpGet("/api/checkpoint/{id}/onnx")]
    public async Task<IActionResult> GetCheckpointOnnx(int id)
    {
        var checkpoint = await _db.Checkpoints
            .Include(c => c.TrainingRun)
            .FirstOrDefaultAsync(c => c.Id == id);
        if (checkpoint is null)
            return NotFound(new { error = $"Checkpoint {id} not found" });

        // If we have cached ONNX data, serve it
        if (checkpoint.OnnxData is { Length: > 0 })
            return File(checkpoint.OnnxData, "application/octet-stream", $"checkpoint-{id}.onnx");

        // Export on-the-fly from model weights
        try
        {
            var config = new GrassmannConfig();
            var model = new GrassmannTranscriptionModel(config);
            model.eval();

            using var ms = new MemoryStream(checkpoint.ModelData);
            model.load(ms);

            var onnxBytes = GrassmannModelExporter.ExportToBytes(model, config);

            // Cache for future requests
            checkpoint.OnnxData = onnxBytes;
            await _db.SaveChangesAsync();

            return File(onnxBytes, "application/octet-stream", $"checkpoint-{id}.onnx");
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { error = $"ONNX export failed: {ex.Message}" });
        }
    }

    [HttpPost("/api/checkpoint/{id}/test-inference")]
    public async Task<IActionResult> TestInference(int id, [FromQuery] string? dataset = null)
    {
        var checkpoint = await _db.Checkpoints.FirstOrDefaultAsync(c => c.Id == id);
        if (checkpoint is null)
            return NotFound(new { error = $"Checkpoint {id} not found" });

        // Pick a random sample from the requested dataset
        var query = _db.Samples.Where(s => s.Trainable && s.Transcript != null && s.Frames >= 50 && s.Frames <= 300);
        if (!string.IsNullOrEmpty(dataset))
            query = query.Where(s => s.Dataset == dataset);

        var count = await query.CountAsync();
        if (count == 0)
            return NotFound(new { error = "No samples found for dataset" });

        var sample = await query.Skip(Random.Shared.Next(count)).FirstOrDefaultAsync();
        if (sample is null)
            return NotFound(new { error = "Sample not found" });

        try
        {
            var config = new GrassmannConfig();
            var model = new GrassmannTranscriptionModel(config);
            model.eval();

            using var ms = new MemoryStream(checkpoint.ModelData);
            model.load(ms);

            // Convert mel bytes to float tensor
            var mel = new float[sample.MelData.Length / 4];
            for (int i = 0; i < mel.Length; i++)
                mel[i] = BitConverter.ToSingle(sample.MelData, i * 4);

            using var input = TorchSharp.torch.tensor(mel, [1, sample.MelBins, sample.Frames]);
            TorchSharp.torch.Tensor output;
            using (TorchSharp.torch.no_grad())
                output = model.forward(input);

            var prediction = CtcDecode(output);
            return Json(new
            {
                sampleId = sample.Id,
                dataset = sample.Dataset,
                frames = sample.Frames,
                groundTruth = sample.Transcript,
                prediction,
            });
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { error = $"Inference failed: {ex.Message}" });
        }
    }

    // Vocab: index 0 = blank (CTC), 1-26 = a-z, 27 = space, 28 = apostrophe
    private static string CtcDecode(TorchSharp.torch.Tensor logProbs)
    {
        const string vocab = "\0abcdefghijklmnopqrstuvwxyz '";
        var data = logProbs.data<float>().ToArray();
        var numFrames = (int)logProbs.shape[0];
        var vocabSize = (int)logProbs.shape[2];
        var chars = new List<char>();
        int prev = -1;
        for (int t = 0; t < numFrames; t++)
        {
            int maxIdx = 0;
            float maxVal = float.NegativeInfinity;
            for (int v = 0; v < vocabSize; v++)
            {
                float val = data[t * vocabSize + v];
                if (val > maxVal) { maxVal = val; maxIdx = v; }
            }
            if (maxIdx != 0 && maxIdx != prev)
                chars.Add(maxIdx < vocab.Length ? vocab[maxIdx] : '?');
            prev = maxIdx;
        }
        return new string(chars.ToArray());
    }

    public IActionResult Privacy() => View();

    [ResponseCache(Duration = 0, Location = ResponseCacheLocation.None, NoStore = true)]
    public IActionResult Error()
    {
        return View(new ErrorViewModel { RequestId = Activity.Current?.Id ?? HttpContext.TraceIdentifier });
    }
}
