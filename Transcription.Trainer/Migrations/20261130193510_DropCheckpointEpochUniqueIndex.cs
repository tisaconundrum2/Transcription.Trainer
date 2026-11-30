using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    /// <inheritdoc />
    public partial class DropCheckpointEpochUniqueIndex : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropIndex(
                name: "idx_checkpoints_run_epoch",
                table: "checkpoints");

            migrationBuilder.CreateIndex(
                name: "idx_checkpoints_run_epoch",
                table: "checkpoints",
                columns: new[] { "training_run_id", "epoch" });
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropIndex(
                name: "idx_checkpoints_run_epoch",
                table: "checkpoints");

            migrationBuilder.CreateIndex(
                name: "idx_checkpoints_run_epoch",
                table: "checkpoints",
                columns: new[] { "training_run_id", "epoch" },
                unique: true);
        }
    }
}
