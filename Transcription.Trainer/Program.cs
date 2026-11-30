using Azure.Identity;
using Azure.ResourceManager;
using Transcription.Trainer;
using Transcription.Trainer.Data;
using Transcription.Trainer.Models;
using Transcription.Trainer.Services;
using Microsoft.EntityFrameworkCore;

// RUN_MODE: "web" = dashboard only, "worker" = training only, unset = both (dev)
var mode = Environment.GetEnvironmentVariable("RUN_MODE")?.ToLowerInvariant();

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddDbContext<MelShardsContext>(options =>
    options.UseNpgsql(builder.Configuration.GetConnectionString("DefaultConnection")));

if (mode != "worker")
{
    builder.Services.AddControllersWithViews();
    var managedIdClientId = builder.Configuration["Azure:ManagedIdentityClientId"];
    Azure.Core.TokenCredential credential = managedIdClientId is not null
        ? new ManagedIdentityCredential(managedIdClientId)
        : new DefaultAzureCredential();
    builder.Services.AddSingleton(new ArmClient(credential));
    builder.WebHost.UseStaticWebAssets();
}

if (mode != "web")
{
    var config = new GrassmannConfig();
    builder.Configuration.GetSection("Training").Bind(config);
    builder.Services.AddSingleton(config);
    builder.Services.AddSingleton<Transcription.Trainer.Logging.TrainingDbLoggerProvider>();
    builder.Services.AddSingleton<ILoggerProvider>(sp =>
        sp.GetRequiredService<Transcription.Trainer.Logging.TrainingDbLoggerProvider>());
    builder.Services.AddSingleton<SamplePoolService>();
    builder.Services.AddSingleton<CheckpointService>();
    builder.Services.AddSingleton<TrainingRunService>();
    builder.Services.AddSingleton<MetricsService>();
    builder.Services.AddSingleton<BatchPreparationService>();
    builder.Services.AddHostedService<Worker>();
}

var app = builder.Build();

if (mode != "worker")
{
    if (!app.Environment.IsDevelopment())
    {
        app.UseExceptionHandler("/Home/Error");
        app.UseHsts();
    }

    app.UseHttpsRedirection();
    app.UseRouting();
    app.UseAuthorization();
    app.UseStaticFiles();
    app.MapControllerRoute(
        name: "default",
        pattern: "{controller=Home}/{action=Index}/{id?}");
}

app.Run();
