import shutil
import os
import sys
import logging
import json

log = logging.getLogger("mq")

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".mq_tool")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")

def check_dependency(tool_name):
    """Check if a binary tool exists in PATH."""
    if not shutil.which(tool_name):
        # Allow checking for local file execution (like ./pentabase_conv)
        if os.path.isfile(tool_name) and os.access(tool_name, os.X_OK):
            return True
        log.error(f"Dependency missing: {tool_name} not found in PATH or is not executable.")
        sys.exit(1)

def get_default_model_path():
    """
    Returns the default path for storing the MQ model.
    Defaults to ~/.mq_tool/model or the path configured in ~/.mq_tool/config.json
    """
    default_path = os.path.join(CONFIG_DIR, "model")
    
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                config = json.load(f)
                saved_path = config.get("default_model_path")
                if saved_path:
                    return saved_path
        except Exception:
            pass
            
    return default_path

def set_default_model_path(path):
    """Persist the default model path in ``~/.mq_tool/config.json``."""
    if not os.path.exists(CONFIG_DIR):
        os.makedirs(CONFIG_DIR, exist_ok=True)
        
    config = {}
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                config = json.load(f)
        except Exception:
            pass
            
    config["default_model_path"] = os.path.abspath(path)
    
    try:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(config, f, indent=4)
    except Exception as e:
        log.warning(f"Failed to save default model path configuration: {e}")
