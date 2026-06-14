from setuptools import setup, find_packages
from setuptools_rust import Binding, RustBin

setup(
    name='mq-tool',
    version='0.4.0',
    description='MQ: Methylation Sequencing Analysis Tool',
    author='Li Mingyang',
    packages=find_packages(),
    py_modules=['mq'],
    include_package_data=True,
    rust_extensions=[
        RustBin("pentabase_conv", path="pentabase_rs/Cargo.toml", debug=False, strip=True)
    ],
    install_requires=[
        'click<8.2',
        'rich-click==1.8.3',
        'rich==13.8.0',
        'pysam==0.23.3',
        'xopen==2.0.2',
        'tqdm==4.67.1',
        'polars==1.36.1',
        'setuptools-rust==1.12.0',
        'huggingface_hub',
        'transformers==4.44.2',
        'tokenizers==0.19.1',
        'datasets==3.5.0',
        'peft==0.13.2',
        'torchvision==0.19.1',
        'torch==2.4.1'
    ],
    entry_points='''
        [console_scripts]
        mq=mq:cli
    ''',
    zip_safe=False,
)