# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 19:53:02 2025

@author: DELL
"""

from setuptools import setup, find_packages

setup(
    name="truth_classifier",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "scikit-learn",
        "numpy",
        "joblib",
    ],
)
