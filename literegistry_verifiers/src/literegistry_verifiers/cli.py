import fire

from .server import serve


def main():
    fire.Fire(serve)
