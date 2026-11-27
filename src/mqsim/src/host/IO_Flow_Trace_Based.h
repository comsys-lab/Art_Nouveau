#ifndef IO_FLOW_TRACE_BASED_H
#define IO_FLOW_TRACE_BASED_H

#include <string>
#include <iostream>
#include <fstream>
#include <unordered_map>
#include <list>
#include "IO_Flow_Base.h"
#include "../ssd/Atnv_Ext.h"
#include "ASCII_Trace_Definition.h"

namespace Host_Components
{
class IO_Flow_Trace_Based : public IO_Flow_Base
{
public:
	IO_Flow_Trace_Based(const sim_object_id_type &name, uint16_t flow_id, LHA_type start_lsa_on_device, LHA_type end_lsa_on_device, uint16_t io_queue_id,
						uint16_t nvme_submission_queue_size, uint16_t nvme_completion_queue_size, IO_Flow_Priority_Class::Priority priority_class, double initial_occupancy_ratio,
						std::string trace_file_path, Trace_Time_Unit time_unit, unsigned int total_replay_count, unsigned int percentage_to_be_simulated,
						HostInterface_Types SSD_device_type, PCIe_Root_Complex *pcie_root_complex, SATA_HBA *sata_hba,
						bool enabled_logging, sim_time_type logging_period, std::string logging_file_path);
	~IO_Flow_Trace_Based();
	Host_IO_Request *Generate_next_request();
	void NVMe_consume_io_request(Completion_Queue_Entry *);
	void SATA_consume_io_request(Host_IO_Request *);
	void Start_simulation();
	void Validate_simulation_config();
	void Execute_simulator_event(MQSimEngine::Sim_Event *);
	void Get_statistics(Utils::Workload_Statistics &stats, LPA_type (*Convert_host_logical_address_to_device_address)(LHA_type lha),
						page_status_type (*Find_NVM_subunit_access_bitmap)(LHA_type lha));

private:
	Trace_Time_Unit time_unit;
	unsigned int percentage_to_be_simulated;
	std::string trace_file_path;
	std::ifstream trace_file;
	unsigned int total_replay_no, replay_counter;
	std::vector<SSD_Components::Atnv_Replay_Stat> replay_stats;
	bool is_management_line();
	bool waiting_replay_barrier = false;//Atnv: the next replay starts after all requests of the current replay complete
	void start_next_replay();
	//Atnv operator-synchronized (closed-loop) replay
	enum class Op_State { ISSUING, WAIT_DATA, WAIT_COMPUTE };
	bool op_mode = false;
	Op_State op_state = Op_State::ISSUING;
	long long cur_op = -1;
	sim_time_type op_start = 0, op_fetch = 0, op_compute = 0, op_stall = 0;
	bool pending_marker = false, pending_eof = false;
	long long pending_op = 0;
	sim_time_type pending_fetch = 0, pending_compute = 0;
	std::unordered_map<long long, uint64_t> outstanding_by_need;
	//A read of an LBA that has an outstanding write (e.g., a block that is demoted and promoted again right away)
	//is submitted after that write completes, so that the device never sees the read overtake the write
	std::unordered_map<LHA_type, unsigned int> outstanding_write_lba;
	std::unordered_map<LHA_type, std::list<Host_IO_Request *>> reads_waiting_for_write;
	bool read_next_line();
	bool is_op_line();
	void op_mode_step();
	void begin_op(long long op, sim_time_type fetch, sim_time_type compute);
	void all_lines_issued();
	void schedule_compute();
	void end_replay_op_mode();
	void update_debug_state();
	static IO_Flow_Trace_Based *op_mode_instance;
	static void trim_done(uint64_t token);
	void handle_management_line();
	unsigned int total_requests_in_file;
	std::vector<std::string> current_trace_line;
	sim_time_type time_offset;
};
} // namespace Host_Components

#endif // !IO_FLOW_TRACE_BASED_H
