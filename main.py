#!/usr/bin/env python3
"""
Main entry point for the Supply Chain Risk Detection system.

Runs the full pipeline:
data_fetching → preprocessing → analysis → aggregation → output
"""

import argparse
import logging
import sys
from workflow import run_agent_cycle
from utils.helpers import safe_serialize

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Supply Chain Risk Detection workflow"
    )
    parser.add_argument(
        "--locations",
        nargs="+",
        default=["Shanghai", "Los Angeles", "Rotterdam", "Singapore"],
        help="List of locations to fetch weather/logistics data for"
    )
    parser.add_argument(
        "--suppliers",
        nargs="+",
        default=["SUPP001", "SUPP002", "SUPP003"],
        help="Supplier IDs to monitor"
    )
    parser.add_argument(
        "--no-news",
        action="store_true",
        help="Disable fetching news data"
    )
    parser.add_argument(
        "--no-weather",
        action="store_true",
        help="Disable fetching weather data"
    )
    parser.add_argument(
        "--no-finance",
        action="store_true",
        help="Disable fetching financial data"
    )
    parser.add_argument(
        "--no-suppliers",
        action="store_true",
        help="Disable fetching supplier data"
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Path to save state output as JSON"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config = {
        "locations": args.locations,
        "supplier_ids": args.suppliers,
        "fetch_news": not args.no_news,
        "fetch_weather": not args.no_weather,
        "fetch_suppliers": not args.no_suppliers,
        "fetch_finance": not args.no_finance
    }

    logger.info("🚀 Starting Supply Chain Risk Detection Workflow...")
    logger.info(f"Configuration: {config}")

    try:
        # Run the full agent cycle
        state = run_agent_cycle(config=config)

        logger.info("✅ Workflow completed successfully")
        logger.info(f"📊 Final Aggregated Result: {state.aggregated_result}")
        logger.info(f"💡 Recommendations: {state.recommendations}")

        # Optionally save to file
        if args.save_json:
            with open(args.save_json, "w") as f:
                f.write(safe_serialize(state.to_dict()))
            logger.info(f"💾 State saved to {args.save_json}")

    except Exception as e:
        logger.exception(f"❌ Workflow failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
