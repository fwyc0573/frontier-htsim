CC = g++
CFLAGS = -Wall -std=c++11 -g -Wsign-compare
#CFLAGS += -fsanitize=address -fno-omit-frame-pointer -fsanitize=undefined
CFLAGS += -O2  
CRT=`pwd`
INCLUDE= -I/$(CRT)/.. -I$(CRT) 
LIB=-L..
DEPS=../libhtsim.a

all:	htsim_tcp htsim_ndp htsim_roce htsim_swift htsim_hpcc htsim_eqds


htsim_tcp: main_tcp.o firstfit.o ../libhtsim.a vl2_topology.o fat_tree_topology.o fat_tree_switch.o dragon_fly_topology.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o multihomed_fat_tree_topology.o star_topology.o rail_topology.o
	$(CC) $(CFLAGS) main_tcp.o firstfit.o vl2_topology.o dragon_fly_topology.o fat_tree_topology.o fat_tree_switch.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o star_topology.o multihomed_fat_tree_topology.o rail_topology.o $(LIB) -lhtsim -o htsim_tcp


htsim_ndp: main_ndp.o firstfit.o ../libhtsim.a vl2_topology.o fat_tree_topology.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o multihomed_fat_tree_topology.o star_topology.o fat_tree_switch.o rail_topology.o rail3_config.o rail3_topology.o rail3_ftlike_topology.o rail_delay_switch.o rail_ocs_config.o rail_ocs_schedule.o rail_ocs_topology.o rail_ocs3_config.o rail_ocs3_port_schedule.o rail_ocs3_topology.o mixnet_config.o mixnet_topology.o ep_group_ocs_topology.o
	$(CC) $(CFLAGS) firstfit.o main_ndp.o vl2_topology.o fat_tree_topology.o fat_tree_switch.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o star_topology.o multihomed_fat_tree_topology.o rail_topology.o rail3_config.o rail3_topology.o rail3_ftlike_topology.o rail_delay_switch.o rail_ocs_config.o rail_ocs_schedule.o rail_ocs_topology.o rail_ocs3_config.o rail_ocs3_port_schedule.o rail_ocs3_topology.o mixnet_config.o mixnet_topology.o ep_group_ocs_topology.o $(LIB) -lhtsim -o htsim_ndp

htsim_eqds: main_eqds.o firstfit.o ../libhtsim.a vl2_topology.o fat_tree_topology.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o multihomed_fat_tree_topology.o star_topology.o fat_tree_switch.o rail_topology.o
	$(CC) $(CFLAGS) firstfit.o main_eqds.o vl2_topology.o fat_tree_topology.o fat_tree_switch.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o star_topology.o multihomed_fat_tree_topology.o rail_topology.o $(LIB) -lhtsim -o htsim_eqds


htsim_roce: main_roce.o firstfit.o ../libhtsim.a vl2_topology.o fat_tree_topology.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o multihomed_fat_tree_topology.o star_topology.o fat_tree_switch.o rail_topology.o
	$(CC) $(CFLAGS) firstfit.o main_roce.o vl2_topology.o fat_tree_topology.o fat_tree_switch.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o star_topology.o multihomed_fat_tree_topology.o rail_topology.o $(LIB) -lhtsim -o htsim_roce

htsim_hpcc: main_hpcc.o firstfit.o ../libhtsim.a vl2_topology.o fat_tree_topology.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o multihomed_fat_tree_topology.o star_topology.o fat_tree_switch.o rail_topology.o
	$(CC) $(CFLAGS) firstfit.o main_hpcc.o vl2_topology.o fat_tree_topology.o fat_tree_switch.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o star_topology.o multihomed_fat_tree_topology.o rail_topology.o $(LIB) -lhtsim -o htsim_hpcc


htsim_swift: main_swift.o firstfit.o ../libhtsim.a vl2_topology.o fat_tree_topology.o fat_tree_switch.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o multihomed_fat_tree_topology.o star_topology.o generic_topology.o rail_topology.o
	$(CC) $(CFLAGS) firstfit.o main_swift.o vl2_topology.o fat_tree_topology.o fat_tree_switch.o bcube_topology.o connection_matrix.o oversubscribed_fat_tree_topology.o shortflows.o star_topology.o multihomed_fat_tree_topology.o generic_topology.o rail_topology.o $(LIB) -lhtsim -o htsim_swift

rail_topology.o: rail_topology.cpp rail_topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail_topology.cpp

rail_ocs_config.o: rail_ocs_config.cpp rail_ocs_config.h config_line.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail_ocs_config.cpp

rail_ocs_schedule.o: rail_ocs_schedule.cpp rail_ocs_schedule.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail_ocs_schedule.cpp

rail_ocs_topology.o: rail_ocs_topology.cpp rail_ocs_topology.h rail_ocs_schedule.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail_ocs_topology.cpp

rail_ocs3_config.o: rail_ocs3_config.cpp rail_ocs3_config.h config_line.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail_ocs3_config.cpp

rail_ocs3_port_schedule.o: rail_ocs3_port_schedule.cpp rail_ocs3_port_schedule.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail_ocs3_port_schedule.cpp

rail_ocs3_topology.o: rail_ocs3_topology.cpp rail_ocs3_topology.h rail_ocs3_port_schedule.h rail_ocs3_config.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail_ocs3_topology.cpp

rail3_config.o: rail3_config.cpp rail3_config.h config_line.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail3_config.cpp

rail3_topology.o: rail3_topology.cpp rail3_topology.h rail3_config.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail3_topology.cpp

rail3_ftlike_topology.o: rail3_ftlike_topology.cpp rail3_ftlike_topology.h rail3_config.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail3_ftlike_topology.cpp

rail_delay_switch.o: rail_delay_switch.cpp rail_delay_switch.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c rail_delay_switch.cpp

mixnet_config.o: mixnet_config.cpp mixnet_config.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c mixnet_config.cpp

mixnet_topology.o: mixnet_topology.cpp mixnet_topology.h topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c mixnet_topology.cpp

ep_group_ocs_topology.o: ep_group_ocs_topology.cpp ep_group_ocs_topology.h rail_ocs_schedule.h topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c ep_group_ocs_topology.cpp


main_tcp.o: main_tcp.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c main_tcp.cpp

main_tcp.o main_roce.o main_hpcc.o main_swift.o main_eqds.o shortflows.o connection_matrix.o main_ndp.o: connection_matrix.h

main_ndp.o: main_ndp.cpp intra_server_transfer.h gps_work.h rail3_config.h rail3_topology.h rail_ocs3_config.h rail_ocs3_topology.h mixnet_config.h mixnet_topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c main_ndp.cpp 

main_roce.o: main_roce.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c main_roce.cpp

main_hpcc.o: main_hpcc.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c main_hpcc.cpp 

main_swift.o: main_swift.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c main_swift.cpp 

star_topology.o: star_topology.cpp star_topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c star_topology.cpp 

generic_topology.o: generic_topology.cpp generic_topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c generic_topology.cpp 

shortflows.o: shortflows.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c shortflows.cpp 

connection_matrix.o: connection_matrix.cpp bcube_topology.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c connection_matrix.cpp 

firstfit.o: firstfit.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c firstfit.cpp

vl2_topology.o: vl2_topology.cpp vl2_topology.h topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c vl2_topology.cpp

bcube_topology.o: bcube_topology.cpp bcube_topology.h topology.h ../matrix.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c bcube_topology.cpp

camcubetopology.o: camcubetopology.cpp camcubetopology.h topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c camcubetopology.cpp

subflow_control.o: subflow_control.cpp subflow_control.h  ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c subflow_control.cpp

fat_tree_topology.o: fat_tree_topology.cpp fat_tree_topology.h topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c fat_tree_topology.cpp

main_waterfill.o: main_waterfill.cpp connection_matrix.h connection_matrix.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c main_waterfill.cpp

dragon_fly_topology.o: dragon_fly_topology.cpp dragon_fly_topology.h topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c dragon_fly_topology.cpp

oversubscribed_fat_tree_topology.o: oversubscribed_fat_tree_topology.cpp oversubscribed_fat_tree_topology.h topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c oversubscribed_fat_tree_topology.cpp

multihomed_fat_tree_topology.o: multihomed_fat_tree_topology.cpp multihomed_fat_tree_topology.h topology.h ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c multihomed_fat_tree_topology.cpp

fat_tree_switch.o: fat_tree_switch.h fat_tree_switch.cpp ${DEPS}
	$(CC) $(INCLUDE) $(CFLAGS) -c fat_tree_switch.cpp

main_eqds.o: main_eqds.cpp
	$(CC) $(INCLUDE) $(CFLAGS) -c main_eqds.cpp 

clean:	
	rm -f *.o htsim_ndp* htsim_swift* htsim_tcp* htsim_dctcp* htsim_roce* htsim_hpcc*
