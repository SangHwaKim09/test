from setuptools import find_packages, setup

package_name = 'recycle_command'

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
    description='자연어 명령을 LLM으로 작업 JSON으로 바꾼다',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'command_parser = recycle_command.command_parser:main',
            'command_input = recycle_command.command_input:main',
        ],
    },
)
