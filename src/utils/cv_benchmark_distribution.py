#!/usr/bin/env python3
"""
Multi-run CV pipeline benchmarking script.
Executes the pipeline multiple times, collects performance metrics, and stores them in CSV.
Optionally cleans up intermediate files after each run.

CSV schema (one row per run):
Image Preprocessing (patch creation)
- preprocess_total_time_sec: End-to-end split stage time (including GDAL retile)
- patches_created: Number of generated patches

Model inferencing
- model_weight_load_time_sec: Time to construct model + load weights
- inferencing_time_sec: Total inference time

Stitch back together
- stitch_time_sec: Time to stitch masks into a full scene

Metadata
- run_number: Integer index of the run (1..N)
- process_dir: Path to the working directory for that run
- original_image_width / original_image_height / original_image_size_mb
- job_id / node_name / timestamp: Identifiers passed from the driver
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import shutil
import re


class CVPipelineBenchmark:
    """Orchestrates multi-run pipeline execution and metrics collection."""
    
    def __init__(self, base_dir, num_runs, job_id, node_name, process_root=None, batch_size=1, cleanup=True):
        self.base_dir = Path(base_dir)
        self.num_runs = num_runs
        self.job_id = job_id
        self.node_name = node_name
        self.batch_size = batch_size
        self.cleanup = cleanup
        # Allow placing intermediate outputs elsewhere (e.g., /tmp for easy cleanup).
        self.process_root = Path(process_root) if process_root else self.base_dir
        
        self.utils_dir = self.base_dir / "src" / "utils"
        self.cnn_dir = self.utils_dir / "cnn"
        self.log_dir = self.base_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.process_root.mkdir(parents=True, exist_ok=True)
        
        self.input_scene = (
            self.base_dir / "dataset" / "manual_annotations" / "scenes" / 
            "images" / "landsat_scenes" / "LC08_L1TP_046031_20200908_20200908_01_RT.TIF"
        )
        
        self.csv_path = self.log_dir / "pipeline_benchmark_results.csv"
        self.results = []
    
    def get_file_size_mb(self, file_path):
        """Get file or directory size in MB.
        
        For files: returns the size in MB.
        For directories: recursively sums all files and returns total size in MB.
        Returns 0.0 if path doesn't exist.
        """
        if os.path.isfile(file_path):
            return os.path.getsize(file_path) / (1024**2)
        elif os.path.isdir(file_path):
            total = 0
            for dirpath, dirnames, filenames in os.walk(file_path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    if os.path.exists(fp):
                        total += os.path.getsize(fp)
            return total / (1024**2)
        return 0.0
    
    def get_gdalinfo_dimensions(self, tif_file):
        """Extract width and height from GeoTIFF image using gdalinfo.
        
        Runs gdalinfo command to parse image metadata and extract pixel dimensions.
        Returns tuple (width, height) in pixels, or (0, 0) if extraction fails.
        """
        try:
            result = subprocess.run(
                ["gdalinfo", str(tif_file)],
                capture_output=True,
                text=True,
                check=True
            )
            match = re.search(r"Size is (\d+), (\d+)", result.stdout)
            if match:
                return int(match.group(1)), int(match.group(2))
        except Exception as e:
            print(f"Warning: gdalinfo failed: {e}")
        return 0, 0
    
    def run_scene_split(self, input_scene, process_dir):
        """Execute scene_split.sh to tile a GeoTIFF into 256x256 patches.
        
        Runs the bash script that uses GDAL to split the input scene into patches.
        Measures elapsed time, counts patches, and calculates total patch directory size.
        Returns dict with success status, timing, patch info, and command output.
        """
        split_start = time.time()
        
        try:
            result = subprocess.run(
                ["bash", str(self.utils_dir / "scene_split.sh"), 
                 "-i", str(input_scene), 
                 "-o", str(process_dir)],
                capture_output=True,
                text=True,
                check=True,
                cwd=str(self.base_dir)
            )
            
            split_end = time.time()
            
            filename = input_scene.stem
            patch_dir = process_dir / f"{filename}_patches"
            patch_count = len(list(patch_dir.glob("*.tif")))
            
            return {
                "success": True,
                "split_time_sec": split_end - split_start,
                "patch_dir": patch_dir,
                "patch_count": patch_count,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        except subprocess.CalledProcessError as e:
            return {
                "success": False,
                "error": str(e),
                "stdout": e.stdout,
                "stderr": e.stderr,
            }
    
    def run_inference(self, patch_dir, infer_out_dir, patch_count):
        """Run generate_inference_folder.py to perform model inference on all patches.
        
        Loads the trained U-Net model, processes all patches through the model,
        and saves prediction masks. Metrics are written to a JSON file by the script.
        Returns dict with success status, timing metrics, model info, and output counts.
        """
        infer_out_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = infer_out_dir / "metrics.json"
        
        try:
            result = subprocess.run(
                ["python", "generate_inference_folder.py",
                 "-i", str(patch_dir),
                 "-o", str(infer_out_dir),
                 "--metrics-output", str(metrics_file),
                 "--batch-size", str(self.batch_size)],
                capture_output=True,
                text=True,
                check=True,
                cwd=str(self.cnn_dir)
            )
            
            # Read metrics from JSON file
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                return {
                    "success": True,
                    "model_weight_load_time_sec": metrics.get("model_weight_load_time_sec", 0.0),
                    "inferencing_time_sec": metrics.get("inferencing_time_sec", 0.0),
                }
            else:
                return {
                    "success": False,
                    "error": "Metrics file not created",
                }
        except subprocess.CalledProcessError as e:
            return {
                "success": False,
                "error": str(e),
            }
    
    def run_stitch(self, infer_out_dir, process_dir):
        """Run stitch_mask.py to combine individual patch predictions into a full scene mask.
        
        Takes all inference output masks and stitches them back into a single full-scene
        GeoTIFF file that matches the original input dimensions.
        Measures and returns the stitching operation time.
        """
        stitch_start = time.time()
        
        try:
            result = subprocess.run(
                ["python", str(self.utils_dir / "stitch_mask.py"),
                 "-i", str(infer_out_dir),
                 "-o", str(process_dir)],
                capture_output=True,
                text=True,
                check=True,
                cwd=str(self.base_dir)
            )
            
            stitch_end = time.time()
            
            return {
                "success": True,
                "stitch_time_sec": stitch_end - stitch_start,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        except subprocess.CalledProcessError as e:
            return {
                "success": False,
                "error": str(e),
                "stdout": e.stdout,
                "stderr": e.stderr,
            }
    
    def cleanup_intermediate_files(self, process_dir):
        """Delete entire process directory including all intermediate files."""
        if process_dir.exists():
            shutil.rmtree(process_dir)
            print(f"  Deleted entire directory: {process_dir}")
    
    def run_single_pipeline(self, run_num):
        """Execute one complete pipeline run (split -> inference -> stitch).
        
        Orchestrates a single benchmark iteration:
        1. Gets original image metadata (dimensions, size)
        2. Splits scene into patches and measures time
        3. Runs inference on patches and extracts model metrics
        4. Stitches results back together
        5. Optionally cleans up all intermediate files
        Returns dict with all collected metrics for this run.
        """
        print(f"\n{'='*60}")
        print(f"Run {run_num}/{self.num_runs}")
        print(f"{'='*60}\n")
        
        process_dir = self.process_root / f"CV_process_{self.job_id}_run{run_num}"
        process_dir.mkdir(parents=True, exist_ok=True)
        
        filename = self.input_scene.stem
        
        # Get original image dimensions and size
        orig_width, orig_height = self.get_gdalinfo_dimensions(self.input_scene)
        orig_size_mb = self.get_file_size_mb(self.input_scene)
        
        metrics = {
            "run_number": run_num,
            "process_dir": str(process_dir),
            "original_image_size_mb": orig_size_mb, 
            "original_image_width": orig_width,
            "original_image_height": orig_height,
            "job_id": self.job_id,
            "node_name": self.node_name,
            "timestamp": datetime.now().isoformat(),
        }
        
        # Step 1: Split
        print("[1/3] Splitting scene into patches...")
        split_result = self.run_scene_split(self.input_scene, process_dir)
        if not split_result["success"]:
            print(f"ERROR in split: {split_result.get('error')}")
            return metrics
        
        metrics.update({
            "preprocess_total_time_sec": split_result["split_time_sec"],
            "patches_created": split_result["patch_count"],
        })
        print(f"  Split time: {split_result['split_time_sec']:.3f}s")
        print(f"  Patches created: {split_result['patch_count']}")
        
        # Step 2: Inference
        print("\n[2/3] Running inference over patches...")
        infer_out_dir = process_dir / f"inference_output"
        infer_result = self.run_inference(split_result["patch_dir"], infer_out_dir, split_result["patch_count"])
        if not infer_result["success"]:
            print(f"ERROR in inference: {infer_result.get('error')}")
            if self.cleanup:
                self.cleanup_intermediate_files(process_dir)
            else:
                print("  Cleanup disabled; preserving process directory for debugging.")
            return metrics
        
        metrics.update({
            "model_weight_load_time_sec": infer_result["model_weight_load_time_sec"],
            "inferencing_time_sec": infer_result["inferencing_time_sec"],
        })
        print(f"  Inference time: {infer_result['inferencing_time_sec']:.3f}s")
        # Outputs count/size omitted per simplified metrics
        
        # Step 3: Stitch
        print("\n[3/3] Stitching masks back into full image...")
        stitch_result = self.run_stitch(infer_out_dir, process_dir)
        if not stitch_result["success"]:
            print(f"ERROR in stitch: {stitch_result.get('error')}")
            metrics["stitch_success"] = False
            if self.cleanup:
                self.cleanup_intermediate_files(process_dir)
            else:
                print("  Cleanup disabled; preserving process directory for debugging.")
            return metrics
        
        metrics.update({
            "stitch_success": True,
            "stitch_time_sec": stitch_result["stitch_time_sec"],
        })
        print(f"  Stitch time: {stitch_result['stitch_time_sec']:.3f}s")
        
        # Calculate totals
        metrics["total_pipeline_time_sec"] = (
            metrics["preprocess_total_time_sec"] + 
            metrics["inferencing_time_sec"] + 
            metrics["stitch_time_sec"]
        )
        
        # Cleanup intermediate files (optional)
        if self.cleanup:
            print("\nCleaning up all files...")
            self.cleanup_intermediate_files(process_dir)
        else:
            print("\nCleanup disabled; retaining process directory:")
            print(f"  {process_dir}")
        
        return metrics
    
    def run_benchmark(self):
        """Execute all pipeline runs and save results to CSV.
        
        Main orchestration method that:
        1. Runs the complete pipeline num_runs times
        2. Collects all metrics from each run
        3. Saves all results to a CSV file for analysis
        4. Prints summary statistics (min/max/avg for each stage)
        """
        print("\n" + "="*60)
        print("CV Pipeline Benchmark - Multi-run Distribution Analysis")
        print("="*60)
        print("")
        
        # Run pipeline multiple times
        for run_num in range(1, self.num_runs + 1):
            metrics = self.run_single_pipeline(run_num)
            self.results.append(metrics)
        
        # Save results to CSV
        self.save_results_to_csv()
        
        print("\n" + "="*60)
        print("Benchmark Complete")
        print("="*60)
        print(f"Results saved to: {self.csv_path}")
        print("\nSummary:")
        self.print_summary()
    
    def save_results_to_csv(self):
        """Save benchmark results to CSV file for distribution analysis.
        
        Converts all run results (list of dicts) into a CSV table with columns
        for each metric. One row per run. File location: logs/pipeline_benchmark_results_{job_id}.csv
        Can be imported into pandas, R, or Excel for statistical analysis and plotting.
        """
        if not self.results:
            print("No results to save.")
            return
        
        # Create CSV filename with job_id
        csv_filename = f"pipeline_benchmark_results_{self.job_id}.csv"
        self.csv_path = self.log_dir / csv_filename
        
        # Define explicit column order: metadata first, then each stage
        fieldnames = [
            # Metadata
            "run_number",
            "timestamp",
            
            # Stage 1: Preprocessing
            "preprocess_total_time_sec",
            "patches_created",
            
            # Stage 2: Inference
            "model_weight_load_time_sec",
            "inferencing_time_sec",
            
            # Stage 3: Stitch
            "stitch_time_sec",
            
            # Overall
            "total_pipeline_time_sec",
        ]
        
        with open(self.csv_path, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self.results)
        
        print(f"\nResults written to: {self.csv_path}")
    
    def print_summary(self):
        """Print a summary of benchmark results with min/max/avg statistics.
        
        Calculates and displays performance statistics for each pipeline stage:
        - Image Preprocessing (patch splitting)
        - Model Inferencing (inference on patches)
        - Stitch (mask stitching)
        - Total Pipeline (all three stages combined)
        Only includes successful runs in the statistics.
        """
        if not self.results:
            return
        
        # Keep runs that at least completed preprocessing; other stages are optional.
        successful_runs = [r for r in self.results if "preprocess_total_time_sec" in r]

        if not successful_runs:
            print("No runs with preprocessing data to summarize.")
            return

        total_times = [r["total_pipeline_time_sec"] for r in successful_runs if "total_pipeline_time_sec" in r]
        
        def get_stats(values):
            if not values:
                return {"min": 0, "max": 0, "avg": 0}
            return {
                "min": min(values),
                "max": max(values),
                "avg": sum(values) / len(values),
            }
        
        print(f"\n  Image Preprocessing:")
        stats = get_stats([r["preprocess_total_time_sec"] for r in successful_runs if "preprocess_total_time_sec" in r])
        print(f"    Min: {stats['min']:.3f}s, Max: {stats['max']:.3f}s, Avg: {stats['avg']:.3f}s")
        
        print(f"\n  Model Inferencing:")
        stats = get_stats([r["inferencing_time_sec"] for r in successful_runs if "inferencing_time_sec" in r])
        print(f"    Min: {stats['min']:.3f}s, Max: {stats['max']:.3f}s, Avg: {stats['avg']:.3f}s")
        
        print(f"\n  Stitch:")
        stats = get_stats([r["stitch_time_sec"] for r in successful_runs if "stitch_time_sec" in r])
        print(f"    Min: {stats['min']:.3f}s, Max: {stats['max']:.3f}s, Avg: {stats['avg']:.3f}s")
        
        print(f"\n  Total Pipeline:")
        stats = get_stats(total_times)
        print(f"    Min: {stats['min']:.3f}s, Max: {stats['max']:.3f}s, Avg: {stats['avg']:.3f}s")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-run CV pipeline benchmarking with metrics collection."
    )
    parser.add_argument("--base-dir", required=True, help="Base project directory")
    parser.add_argument("--num-runs", type=int, default=3, help="Number of pipeline runs (default: 3)")
    parser.add_argument("--job-id", default="local", help="SLURM job ID or custom identifier")
    parser.add_argument("--node-name", default="unknown", help="Node name")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for inference (default: 1)")
    parser.add_argument(
        "--process-root",
        default=None,
        help="Root directory for per-run process folders (e.g., /tmp/activefire). Defaults to base-dir if not set.",
    )
    cleanup_group = parser.add_mutually_exclusive_group()
    cleanup_group.add_argument(
        "--cleanup",
        dest="cleanup",
        action="store_true",
        help="Delete per-run process directories after each run (default).",
    )
    cleanup_group.add_argument(
        "--no-cleanup",
        dest="cleanup",
        action="store_false",
        help="Keep per-run process directories for inspection/debugging.",
    )
    parser.set_defaults(cleanup=True)
    
    args = parser.parse_args()
    
    benchmark = CVPipelineBenchmark(
        base_dir=args.base_dir,
        num_runs=args.num_runs,
        job_id=args.job_id,
        node_name=args.node_name,
        process_root=args.process_root or args.base_dir,
        batch_size=args.batch_size,
        cleanup=args.cleanup,
    )
    
    benchmark.run_benchmark()


if __name__ == "__main__":
    main()
