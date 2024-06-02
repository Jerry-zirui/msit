import os

class QuantConfig:
    def __init__(self, config_path, 
                       modle_name):
        if not isinstance(config_path, str):
            raise ValueError("config_path must be a string")
        if not isinstance(modle_name, str):
            raise ValueError("modle_name must be a string")
        if not os.path.exits(config_path):
            raise FileNotFoundError("config file not found")
        
        self.config_path = config_path


