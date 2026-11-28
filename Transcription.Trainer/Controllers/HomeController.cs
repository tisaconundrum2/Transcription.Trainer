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
    public async Task<IActionResult> StartTrainingJob()
    {
        try
        {
            var job = await GetJobResourceAsync();
            var operation = await job.StartAsync(Azure.WaitUntil.Started, new ContainerAppJobExecutionTemplate());
            return Ok(new { message = "Training job started", hasCompleted = operation.HasCompleted });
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
                executions.Add(new
                {
                    name = exec.Data.Name,
                    status = exec.Data.Status?.ToString(),
                    startTime = exec.Data.StartOn,
                    endTime = exec.Data.EndOn,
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
                r.BestLoss,
                r.StartedAt,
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
