using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    /// <inheritdoc />
    public partial class StoreCheckpointsAsBytea : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "model_path",
                table: "checkpoints");

            migrationBuilder.DropColumn(
                name: "onnx_path",
                table: "checkpoints");

            migrationBuilder.DropColumn(
                name: "optimizer_path",
                table: "checkpoints");

            migrationBuilder.AddColumn<byte[]>(
                name: "model_data",
                table: "checkpoints",
                type: "bytea",
                nullable: false,
                defaultValue: new byte[0]);

            migrationBuilder.AddColumn<byte[]>(
                name: "onnx_data",
                table: "checkpoints",
                type: "bytea",
                nullable: true);

            migrationBuilder.AddColumn<byte[]>(
                name: "optimizer_data",
                table: "checkpoints",
                type: "bytea",
                nullable: false,
                defaultValue: new byte[0]);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "model_data",
                table: "checkpoints");

            migrationBuilder.DropColumn(
                name: "onnx_data",
                table: "checkpoints");

            migrationBuilder.DropColumn(
                name: "optimizer_data",
                table: "checkpoints");

            migrationBuilder.AddColumn<string>(
                name: "model_path",
                table: "checkpoints",
                type: "text",
                nullable: false,
                defaultValue: "");

            migrationBuilder.AddColumn<string>(
                name: "onnx_path",
                table: "checkpoints",
                type: "text",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "optimizer_path",
                table: "checkpoints",
                type: "text",
                nullable: false,
                defaultValue: "");
        }
    }
}
