"""ROS 2 to FIWARE without a program in between.

Orion-LD has a DDS module of its own.  Started with ``-wip dds`` and a mapping
file it joins the ROS 2 graph like any other participant, and a message on a
mapped topic becomes the value of an NGSI-LD attribute:

    HARVEST -> ROS 2 nodes (Vulcanexus Jazzy) -> Fast DDS -> Orion-LD -> NGSI-LD
                                                    -> history -> Analytics

This package is everything the two sides must agree on, in plain Python that
runs in the ROS containers, in the HARVEST image and on the host alike:

* ``manifest``      which topic is which attribute, and who may write it
* ``mapping``       the broker's configuration, generated from the manifest
* ``observations``  the message that carries readings with run, time and number
* ``values``        reading an attribute that DDS has written
* ``health``        which link of the chain works, each on evidence of its own
* ``sandbox``       the harmless command of the test stack

The architecture, the eligibility rules and the validation method come from
HARMONY and WISEPACK; ``NOTICE.md`` says what was taken from where.
"""
