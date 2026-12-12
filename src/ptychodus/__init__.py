from importlib.metadata import version, PackageNotFoundError
from typing import Final

try:
    __version__ = version('ptychodus')
except PackageNotFoundError:
    # package is not installed
    __version__ = 'unknown'

__all__ = [
    'api',
    'cli',
    'model',
    'view',
    'controller',
    'PROGRAM_NAME',
    'VERSION_STRING',
    '__version__',
]

PROGRAM_NAME: Final[str] = 'ptychodus'
VERSION_STRING: Final[str] = f'{PROGRAM_NAME} {__version__}'
