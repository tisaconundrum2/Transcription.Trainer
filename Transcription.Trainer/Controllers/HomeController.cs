using System.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Controllers;

public class HomeController : Controller
{
    private readonly MelShardsContext _db;

    public HomeController(MelShardsContext db) => _db = db;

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

    public IActionResult Privacy() => View();

    [ResponseCache(Duration = 0, Location = ResponseCacheLocation.None, NoStore = true)]
    public IActionResult Error()
    {
        return View(new ErrorViewModel { RequestId = Activity.Current?.Id ?? HttpContext.TraceIdentifier });
    }
}
