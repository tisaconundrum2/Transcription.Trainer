using System.Diagnostics;
using Azure.Identity;
using Azure.ResourceManager;
using Azure.ResourceManager.AppContainers;
using Azure.ResourceManager.AppContainers.Models;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;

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
    public async Task<IActionResult> GetCheckpoints(int runId)
    {
        var checkpoints = await _db.Checkpoints
            .Where(c => c.TrainingRunId == runId)
            .OrderBy(c => c.Epoch)
            .Select(c => new
            {
                c.Id,
                c.Epoch,
                c.TrainLoss,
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
    public async Task<IActionResult> GetBatchLosses(int runId, [FromQuery] long? afterId = null)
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
                r.CorrelationId,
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
            await foreach (var exec in job.GetContainerAppJobExecutions())
            {
                if (exec.Data.Status?.ToString() is "Running" or "Processing" or "Unknown")
                {
                    try
                    {
                        await exec.StopExecutionJobAsync(Azure.WaitUntil.Started);
                        stopped.Add(exec.Data.Name);
                    }
                    catch { }
                }
            }

            // Build execution template with config overrides as env vars
            var template = new ContainerAppJobExecutionTemplate();
            if (request is not null && (request.BatchSize > 0 || request.LearningRate > 0 || request.Epochs > 0))
            {
                // Must include image when overriding containers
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
                if (request.BatchSize > 0)
                    container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__BatchSize", Value = request.BatchSize.ToString() });
                if (request.LearningRate > 0)
                    container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__LearningRate", Value = request.LearningRate.ToString() });
                if (request.Epochs > 0)
                    container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__Epochs", Value = request.Epochs.ToString() });
                template.Containers.Add(container);
            }

            var operation = await job.StartAsync(Azure.WaitUntil.Started, template);
            var stoppedMsg = stopped.Count > 0 ? $" (stopped {string.Join(", ", stopped)})" : "";
            return Ok(new { message = $"Training job started{stoppedMsg}", hasCompleted = operation.HasCompleted });
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { error = ex.Message });
        }
    }

    public record TrainingStartRequest(int BatchSize = 0, float LearningRate = 0, int Epochs = 0);

    [HttpPost("/api/training/branch")]
    public async Task<IActionResult> BranchFromCheckpoint([FromBody] BranchRequest request)
    {
        try
        {
            var checkpoint = await _db.Checkpoints.FindAsync(request.CheckpointId);
            if (checkpoint is null)
                return NotFound(new { error = $"Checkpoint {request.CheckpointId} not found" });

            // Pre-create the training run with a correlation ID so the worker can find it immediately
            var correlationId = Guid.NewGuid().ToString("N");
            var run = new TrainingRun
            {
                RunName = $"branch-cp{request.CheckpointId}-{DateTime.UtcNow:yyyyMMdd-HHmmss}",
                Status = "pending",
                CorrelationId = correlationId,
            };
            _db.TrainingRuns.Add(run);
            await _db.SaveChangesAsync();

            var job = await GetJobResourceAsync();

            var stopped = new List<string>();
            await foreach (var exec in job.GetContainerAppJobExecutions())
            {
                if (exec.Data.Status?.ToString() is "Running" or "Processing" or "Unknown")
                {
                    try { await exec.StopExecutionJobAsync(Azure.WaitUntil.Started); stopped.Add(exec.Data.Name); }
                    catch { }
                }
            }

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

            container.Env.Add(new ContainerAppEnvironmentVariable { Name = "Training__CorrelationId", Value = correlationId });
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
                var corrId = exec.Data.Template?.Containers?.FirstOrDefault()?.Env
                    ?.FirstOrDefault(e => e.Name == "Training__CorrelationId")?.Value;
                executions.Add(new
                {
                    name = exec.Data.Name,
                    status = exec.Data.Status?.ToString(),
                    startTime = exec.Data.StartOn,
                    endTime = exec.Data.EndOn,
                    correlationId = corrId,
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
            var subId = _config["Azure:SubscriptionId"]!;
            var rg = _config["Azure:ResourceGroup"] ?? "rg-transcription-trainer";
            var jobName = _config["Azure:WorkerJobName"] ?? "trainer-worker";

            // Use az containerapp logs via the REST API — SDK doesn't expose log streaming directly,
            // so we query the Log Analytics workspace tied to the Container Apps environment
            var envName = _config["Azure:EnvironmentName"] ?? "cae-transcription-trainer";

            var sub = _arm.GetSubscriptionResource(new Azure.Core.ResourceIdentifier($"/subscriptions/{subId}"));
            var rgResource = (await sub.GetResourceGroupAsync(rg)).Value;
            var env = (await rgResource.GetContainerAppManagedEnvironmentAsync(envName)).Value;

            var workspaceId = env.Data.AppLogsConfiguration?.LogAnalyticsConfiguration?.CustomerId;
            if (workspaceId is null)
                return Json(new { lines = new[] { "Log Analytics not configured on environment" } });

            // Query logs via Log Analytics REST API
            var query = executionName is not null
                ? $"ContainerAppConsoleLogs_CL | where ContainerGroupName_s contains '{executionName}' | order by TimeGenerated desc | take 100 | project TimeGenerated, Log_s"
                : $"ContainerAppConsoleLogs_CL | where ContainerAppName_s == '{jobName}' | order by TimeGenerated desc | take 100 | project TimeGenerated, Log_s";

            return Json(new { workspaceId, query, note = "Use /api/training/logs/stream for real-time" });
        }
        catch (Exception ex)
        {
            return StatusCode(500, new { error = ex.Message });
        }
    }

    [HttpGet("/api/training/logs/stream")]
    public async Task GetLogStream([FromQuery] int? runId = null)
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
                    .Select(r => (int?)r.Id)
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

    public IActionResult Privacy() => View();

    [ResponseCache(Duration = 0, Location = ResponseCacheLocation.None, NoStore = true)]
    public IActionResult Error()
    {
        return View(new ErrorViewModel { RequestId = Activity.Current?.Id ?? HttpContext.TraceIdentifier });
    }
}
