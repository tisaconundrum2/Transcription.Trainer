using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    /// <inheritdoc />
    public partial class AddBatchProgressToTrainingRun : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<int>(
                name: "current_batch",
                table: "training_runs",
                type: "integer",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "current_loss",
                table: "training_runs",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<int>(
                name: "total_batches",
                table: "training_runs",
                type: "integer",
                nullable: true);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "current_batch",
                table: "training_runs");

            migrationBuilder.DropColumn(
                name: "current_loss",
                table: "training_runs");

            migrationBuilder.DropColumn(
                name: "total_batches",
                table: "training_runs");
        }
    }
}
