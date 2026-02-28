"""
Flask Backend Configuration
"""
import os
from typing import Literal
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Backend configuration"""
    
    # Server Configuration
    PORT: int = int(os.getenv('PORT', '5000'))
    HOST: str = os.getenv('HOST', '0.0.0.0')
    ENV: Literal['development', 'production', 'test'] = os.getenv('FLASK_ENV', 'development')  # type: ignore
    
    # Frontend Configuration
    FRONTEND_URL: str = os.getenv('FRONTEND_URL', 'http://localhost:5173')
    
    # ML Backend Configuration
    ML_BACKEND_URL: str = os.getenv('ML_BACKEND_URL', 'http://localhost:8000')
    ML_BACKEND_TIMEOUT: int = int(os.getenv('ML_BACKEND_TIMEOUT', '60'))
    
    # Request Limits
    MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024  # 16MB
    
    # CORS Configuration
    CORS_ORIGINS: list[str] = [FRONTEND_URL, 'http://localhost:5173']
    
    # Logging
    LOG_LEVEL: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = os.getenv('LOG_LEVEL', 'INFO')  # type: ignore
    
    @classmethod
    def is_production(cls) -> bool:
        return cls.ENV == 'production'
    
    @classmethod
    def print_config(cls):
        """Print configuration on startup"""
        print("\n" + "="*50)
        print("🔧 Flask Backend Configuration")
        print("="*50)
        print(f"Environment:     {cls.ENV}")
        print(f"Host:            {cls.HOST}")
        print(f"Port:            {cls.PORT}")
        print(f"Frontend URL:    {cls.FRONTEND_URL}")
        print(f"ML Backend:      {cls.ML_BACKEND_URL}")
        print(f"Log Level:       {cls.LOG_LEVEL}")
        print("="*50 + "\n")


config = Config()
