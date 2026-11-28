using Transcription.Trainer;
using Transcription.Trainer.Data;
using Microsoft.EntityFrameworkCore;

// RUN_MODE: "web" = dashboard only, "worker" = training only, unset = both (dev)
var mode = Environment.GetEnvironmentVariable("RUN_MODE")?.ToLowerInvariant();

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddDbContext<MelShardsContext>(options =>
    options.UseNpgsql(builder.Configuration.GetConnectionString("DefaultConnection")));

if (mode != "worker")
    builder.Services.AddControllersWithViews();

if (mode != "web")
    builder.Services.AddHostedService<Worker>();

if (mode != "worker")
    builder.WebHost.UseStaticWebAssets();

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
