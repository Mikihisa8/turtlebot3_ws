from setuptools import find_packages, setup

package_name = 'my_cam'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ishino',
    maintainer_email='ishino@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'my_cam_node = my_cam.my_cam_node:main',
            'yolo_node = my_cam.yolo_node:main',
            'object_position_estimator = my_cam.object_position_estimator:main',
            'map_plotter_node = my_cam.map_plotter_node:main',
            'slam_publish_node = my_cam.slam_publish_node:main',
            'raw_cam_node = my_cam.raw_cam_node:main',
            'yolo_small_node = my_cam.yolo_small_node:main',
            'custom_cam_node = my_cam.custom_cam_node:main'
        ],
    },
)
