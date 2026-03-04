import os
from setuptools import find_packages, setup
import pathlib

lib_folder = os.path.dirname(os.path.realpath(__file__))
requirement_path = lib_folder + '/requirements.txt'
install_requires = []
if os.path.isfile(requirement_path):
    with open(requirement_path) as f:
        install_requires = f.read().splitlines()

HERE = pathlib.Path(__file__).parent
README = (HERE / "README.md").read_text()

setup(
    name="ffr-marl",
    version="1.0.0",
    description="Multi-Agent Deep Reinforcement Learning for Fast Frequency Response in IBR-based Hybrid Power Plants",
    long_description=README,
    long_description_content_type="text/markdown",
    author="Muhammad Ikram, Daryoush Habibi, Asma Aziz",
    author_email="m.ikram@ecu.edu.au",
    url="https://github.com/ikram-ecu/ffr-marl",
    packages=find_packages(exclude=["scripts", "results"]),
    license="MIT",
    python_requires=">=3.8",
    package_data={'': ['*.yaml']},
    include_package_data=True,
    install_requires=install_requires,
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
