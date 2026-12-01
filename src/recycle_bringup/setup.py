from glob import glob

from setuptools import find_packages, setup

package_name = 'recycle_bringup'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config/common', glob('config/common/*.yaml')),
        ('share/' + package_name + '/config/sim', glob('config/sim/*.yaml')),
        ('share/' + package_name + '/config/real',
         glob('config/real/*.yaml') + glob('config/real/*.xml')),
        ('share/' + package_name + '/config/sim/map', glob('config/sim/map/*')),
        ('share/' + package_name + '/config/real/map', glob('config/real/map/*')),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pa16',
    maintainer_email='pa16@todo.todo',
    description='미션 launch와 공통 설정 (sim/real)',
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
