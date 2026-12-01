from glob import glob

from setuptools import find_packages, setup

package_name = 'recycle_perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/prompts', glob('prompts/*.txt')),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pa16',
    maintainer_email='pa16@todo.todo',
    description='depth 분할, VLM 대상 선택·보류, 놓기 결과 확인',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'object_segmenter = recycle_perception.object_segmenter:main',
            'vlm_selector = recycle_perception.vlm_selector:main',
            'placement_verifier = recycle_perception.placement_verifier:main',
        ],
    },
)
