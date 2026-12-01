from setuptools import find_packages, setup

package_name = 'recycle_manipulation'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pa16',
    maintainer_email='pa16@todo.todo',
    description='VLA 출력 검사와 집기·놓기 제어',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'vla_adapter = recycle_manipulation.vla_adapter:main',
            'arm_controller = recycle_manipulation.arm_controller:main',
        ],
    },
)
