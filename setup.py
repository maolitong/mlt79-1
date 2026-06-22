from setuptools import setup, find_packages

setup(
    name="synth_privacy_tool",
    version="0.1.0",
    description="表格数据合成与隐私评估工具",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.10.0",
        "click>=8.1.0",
    ],
    entry_points={
        "console_scripts": [
            "synth-tool=synth_privacy_tool.main:cli",
        ],
    },
)
