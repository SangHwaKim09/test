from glob import glob
from pathlib import Path

from setuptools import find_packages, setup

package_name = 'recycle_simulation'


def asset_files():
    """assets/ 아래 파일을 폴더 구조 그대로 share/에 설치한다."""
    files = {}
    for path in Path('assets').rglob('*'):
        if path.is_file():
            files.setdefault(str(path.parent), []).append(str(path))
    return [('share/' + package_name + '/' + folder, paths)
            for folder, paths in sorted(files.items())]


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/isaac', glob('isaac/*.py')),
    ] + asset_files(),
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pa16',
    maintainer_email='pa16@todo.todo',
    description='Isaac Sim 프로젝트 3 공통 맵 (발제 에셋)',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        ],
    },
)
