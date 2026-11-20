#include "IO_Flow_Trace_Based.h"
#include "../utils/StringTools.h"
#include "ASCII_Trace_Definition.h"
#include "../utils/DistributionTypes.h"

namespace Host_Components
{
//MQSim's tokenizer keeps the delimiter at the end of every token except the last one; strip it so that
//the type column is parsed correctly when the optional flags column is present.
static void trim_trace_tokens(std::vector<std::string> &tokens)
{
	for (auto &t : tokens)
	{
		while (!t.empty() && (t.back() == ASCIILineDelimiter || t.back() == '\r' || t.back() == '\t'))
			t.pop_back();
	}
}

IO_Flow_Trace_Based::IO_Flow_Trace_Based(const sim_object_id_type &name, uint16_t flow_id, LHA_type start_lsa_on_device, LHA_type end_lsa_on_device, uint16_t io_queue_id,
										 uint16_t nvme_submission_queue_size, uint16_t nvme_completion_queue_size, IO_Flow_Priority_Class::Priority priority_class, double initial_occupancy_ratio,
										 std::string trace_file_path, Trace_Time_Unit time_unit, unsigned int total_replay_count, unsigned int percentage_to_be_simulated,
										 HostInterface_Types SSD_device_type, PCIe_Root_Complex *pcie_root_complex, SATA_HBA *sata_hba,
										 bool enabled_logging, sim_time_type logging_period, std::string logging_file_path) : IO_Flow_Base(name, flow_id, start_lsa_on_device, end_lsa_on_device, io_queue_id, nvme_submission_queue_size, nvme_completion_queue_size, priority_class, 0, initial_occupancy_ratio, 0, SSD_device_type, pcie_root_complex, sata_hba, enabled_logging, logging_period, logging_file_path),
																															  trace_file_path(trace_file_path), time_unit(time_unit), total_replay_no(total_replay_count), percentage_to_be_simulated(percentage_to_be_simulated),
																															  total_requests_in_file(0), time_offset(0)
{
	replay_counter = 0;
	SSD_Components::Atnv_Ext::Register_replay_stats(trace_file_path, &replay_stats);
	if (percentage_to_be_simulated > 100)
	{
		percentage_to_be_simulated = 100;
		PRINT_MESSAGE("Bad value for percentage of trace file! It is set to 100 % ");
	}
}

IO_Flow_Trace_Based::~IO_Flow_Trace_Based()
{
}

Host_IO_Request *IO_Flow_Trace_Based::Generate_next_request()
{
	if (current_trace_line.size() == 0 || STAT_generated_request_count >= total_requests_to_be_generated)
	{
		return NULL;
	}

	Host_IO_Request *request = new Host_IO_Request;
	if (current_trace_line[ASCIITraceTypeColumn].compare(ASCIITraceWriteCode) == 0)
	{
		request->Type = Host_IO_Request_Type::WRITE;
		STAT_generated_write_request_count++;
	}
	else
	{
		request->Type = Host_IO_Request_Type::READ;
		STAT_generated_read_request_count++;
	}

	char *pEnd;
	request->LBA_count = std::strtoul(current_trace_line[ASCIITraceSizeColumn].c_str(), &pEnd, 0);

	request->Start_LBA = std::strtoull(current_trace_line[ASCIITraceAddressColumn].c_str(), &pEnd, 0);
	if (request->Start_LBA <= (end_lsa_on_device - start_lsa_on_device))
	{
		request->Start_LBA += start_lsa_on_device;
	}
	else
	{
		request->Start_LBA = start_lsa_on_device + request->Start_LBA % (end_lsa_on_device - start_lsa_on_device);
	}

	request->Arrival_time = Simulator->Time();
	if (current_trace_line.size() > ASCIITraceFlagsColumn)
	{
		request->Atnv_flags = (uint32_t)std::strtoul(current_trace_line[ASCIITraceFlagsColumn].c_str(), &pEnd, 0);
	}
	request->Replay_id = replay_counter;
	if (replay_stats.size() <= replay_counter)
	{
		replay_stats.resize(replay_counter + 1);
	}
	SSD_Components::Atnv_Replay_Stat &rs = replay_stats[replay_counter];
	if (rs.First_arrival == INVALID_TIME)
	{
		rs.First_arrival = request->Arrival_time;
	}
	rs.Last_arrival = request->Arrival_time;
	if (request->Type == Host_IO_Request_Type::READ)
	{
		rs.Read_requests++;
		if (rs.First_read_arrival == INVALID_TIME)
			rs.First_read_arrival = request->Arrival_time;
	}
	else
	{
		rs.Write_requests++;
		if (rs.First_write_arrival == INVALID_TIME)
			rs.First_write_arrival = request->Arrival_time;
	}
	STAT_generated_request_count++;

	return request;
}

bool IO_Flow_Trace_Based::is_management_line()
{
	return current_trace_line.size() > ASCIITraceTypeColumn &&
		   (current_trace_line[ASCIITraceTypeColumn].compare(ASCIITraceTrimCode) == 0 || current_trace_line[ASCIITraceTypeColumn].compare(ASCIITraceReserveCode) == 0);
}

void IO_Flow_Trace_Based::handle_management_line()
{
	//Atnv management commands (TRIM / RESERVE) are applied directly to the FTL at their arrival time
	char *pEnd;
	LHA_type lba = std::strtoull(current_trace_line[ASCIITraceAddressColumn].c_str(), &pEnd, 0);
	LHA_type size = std::strtoull(current_trace_line[ASCIITraceSizeColumn].c_str(), &pEnd, 0);
	uint32_t flags = 0;
	if (current_trace_line.size() > ASCIITraceFlagsColumn)
	{
		flags = (uint32_t)std::strtoul(current_trace_line[ASCIITraceFlagsColumn].c_str(), &pEnd, 0);
	}
	unsigned int spp = SSD_Components::Atnv_Ext::Sectors_per_page();
	LPA_type start_lpa = lba / spp;
	LPA_type end_lpa = (lba + (size > 0 ? size : 1) - 1) / spp;
	if (current_trace_line[ASCIITraceTypeColumn].compare(ASCIITraceTrimCode) == 0)
	{
		SSD_Components::Atnv_Ext::Handle_trim(flow_id, start_lpa, end_lpa - start_lpa + 1, (flags & SSD_Components::ATNV_FLAG_TRIM_DEFERRED) != 0 || SSD_Components::Atnv_Ext::Free_ftl(flags));
	}
	else
	{
		SSD_Components::Atnv_Ext::Handle_reserve(flow_id, start_lpa, end_lpa - start_lpa + 1);
	}
	if (replay_stats.size() <= replay_counter)
	{
		replay_stats.resize(replay_counter + 1);
	}
	replay_stats[replay_counter].Mgmt_requests++;
	STAT_generated_request_count++;
}

void IO_Flow_Trace_Based::NVMe_consume_io_request(Completion_Queue_Entry *io_request)
{
	auto req_itr = nvme_software_request_queue.find(io_request->Command_Identifier);
	if (req_itr != nvme_software_request_queue.end() && req_itr->second != NULL)
	{
		Host_IO_Request *request = req_itr->second;
		if (replay_stats.size() <= request->Replay_id)
		{
			replay_stats.resize(request->Replay_id + 1);
		}
		SSD_Components::Atnv_Replay_Stat &rs = replay_stats[request->Replay_id];
		sim_time_type now = Simulator->Time();
		rs.Completed_requests++;
		if (now > rs.Last_completion)
			rs.Last_completion = now;
		if (request->Type == Host_IO_Request_Type::READ)
		{
			rs.Read_bytes += (uint64_t)request->LBA_count * SECTOR_SIZE_IN_BYTE;
			rs.Sum_read_device_time += now - request->Enqueue_time;
			rs.Sum_read_delay += now - request->Arrival_time;
			if (now > rs.Last_read_completion)
				rs.Last_read_completion = now;
		}
		else
		{
			rs.Write_bytes += (uint64_t)request->LBA_count * SECTOR_SIZE_IN_BYTE;
			rs.Sum_write_device_time += now - request->Enqueue_time;
			rs.Sum_write_delay += now - request->Arrival_time;
			if (now > rs.Last_write_completion)
				rs.Last_write_completion = now;
		}
	}
	IO_Flow_Base::NVMe_consume_io_request(io_request);
	IO_Flow_Base::NVMe_update_and_submit_completion_queue_tail();
	if (waiting_replay_barrier && replay_counter < replay_stats.size())
	{
		SSD_Components::Atnv_Replay_Stat &cur = replay_stats[replay_counter];
		if (cur.Completed_requests >= cur.Read_requests + cur.Write_requests)
		{
			waiting_replay_barrier = false;
			if (STAT_generated_request_count < total_requests_to_be_generated)
			{
				start_next_replay();
			}
		}
	}
}

void IO_Flow_Trace_Based::SATA_consume_io_request(Host_IO_Request *io_request)
{
	IO_Flow_Base::SATA_consume_io_request(io_request);
}

void IO_Flow_Trace_Based::Start_simulation()
{
	IO_Flow_Base::Start_simulation();
	std::string trace_line;
	char *pEnd;

	trace_file.open(trace_file_path, std::ios::in);
	if (!trace_file.is_open())
	{
		PRINT_ERROR("Error while opening input trace file: " << trace_file_path)
	}
	PRINT_MESSAGE("Investigating input trace file: " << trace_file_path);

	sim_time_type last_request_arrival_time = 0;
	while (std::getline(trace_file, trace_line))
	{
		Utils::Helper_Functions::Remove_cr(trace_line);
		current_trace_line.clear();
		Utils::Helper_Functions::Tokenize(trace_line, ASCIILineDelimiter, current_trace_line);
		trim_trace_tokens(current_trace_line);
		if (!ASCII_LINE_SIZE_OK(current_trace_line.size()))
		{
			break;
		}
		total_requests_in_file++;
		sim_time_type prev_time = last_request_arrival_time;
		last_request_arrival_time = std::strtoll(current_trace_line[ASCIITraceTimeColumn].c_str(), &pEnd, 10);
		if (last_request_arrival_time < prev_time)
		{
			PRINT_ERROR("Unexpected request arrival time: " << last_request_arrival_time << "\nMQSim expects request arrival times to be monotonically increasing in the input trace!")
		}
	}

	trace_file.close();
	PRINT_MESSAGE("Trace file: " << trace_file_path << " seems healthy");

	if (total_replay_no == 1)
	{
		total_requests_to_be_generated = (int)(((double)percentage_to_be_simulated / 100) * total_requests_in_file);
	}
	else
	{
		total_requests_to_be_generated = total_requests_in_file * total_replay_no;
	}

	trace_file.open(trace_file_path);
	current_trace_line.clear();
	std::getline(trace_file, trace_line);
	Utils::Helper_Functions::Remove_cr(trace_line);
	Utils::Helper_Functions::Tokenize(trace_line, ASCIILineDelimiter, current_trace_line);
		trim_trace_tokens(current_trace_line);
	Simulator->Register_sim_event(std::strtoll(current_trace_line[ASCIITraceTimeColumn].c_str(), &pEnd, 10), this);
}

void IO_Flow_Trace_Based::Validate_simulation_config()
{
}

void IO_Flow_Trace_Based::Execute_simulator_event(MQSimEngine::Sim_Event *)
{
	if (is_management_line())
	{
		if (current_trace_line.size() > 0 && STAT_generated_request_count < total_requests_to_be_generated)
		{
			handle_management_line();
		}
	}
	else
	{
		Host_IO_Request *request = Generate_next_request();
		if (request != NULL)
		{
			Submit_io_request(request);
		}
	}

	if (STAT_generated_request_count < total_requests_to_be_generated)
	{
		std::string trace_line;
		if (std::getline(trace_file, trace_line))
		{
			Utils::Helper_Functions::Remove_cr(trace_line);
			current_trace_line.clear();
			Utils::Helper_Functions::Tokenize(trace_line, ASCIILineDelimiter, current_trace_line);
		trim_trace_tokens(current_trace_line);
		}
		else
		{
			//End of the trace file: the next replay (e.g., the next decode step) starts only after all
			//requests of the current replay have been completed (closed-loop replay)
			SSD_Components::Atnv_Replay_Stat &rs = replay_stats[replay_counter];
			if (rs.Completed_requests < rs.Read_requests + rs.Write_requests)
			{
				waiting_replay_barrier = true;
				return;
			}
			start_next_replay();
			return;
		}
		char *pEnd;
		Simulator->Register_sim_event(time_offset + std::strtoll(current_trace_line[ASCIITraceTimeColumn].c_str(), &pEnd, 10), this);
	}
}

void IO_Flow_Trace_Based::start_next_replay()
{
	std::string trace_line;
	trace_file.close();
	trace_file.open(trace_file_path);
	replay_counter++;
	if (replay_stats.size() <= replay_counter)
	{
		replay_stats.resize(replay_counter + 1);
	}
	time_offset = Simulator->Time();
	std::getline(trace_file, trace_line);
	Utils::Helper_Functions::Remove_cr(trace_line);
	current_trace_line.clear();
	Utils::Helper_Functions::Tokenize(trace_line, ASCIILineDelimiter, current_trace_line);
	trim_trace_tokens(current_trace_line);
	PRINT_MESSAGE("* Replay round " << replay_counter << " of " << total_replay_no << " started for " << ID())
	char *pEnd;
	Simulator->Register_sim_event(time_offset + std::strtoll(current_trace_line[ASCIITraceTimeColumn].c_str(), &pEnd, 10), this);
}

void IO_Flow_Trace_Based::Get_statistics(Utils::Workload_Statistics &stats, LPA_type (*Convert_host_logical_address_to_device_address)(LHA_type lha),
										 page_status_type (*Find_NVM_subunit_access_bitmap)(LHA_type lha))
{
	stats.Type = Utils::Workload_Type::TRACE_BASED;
	stats.Stream_id = io_queue_id - 1; //In MQSim, there is a simple relation between stream id and the io_queue_id of NVMe
	stats.Min_LHA = start_lsa_on_device;
	stats.Max_LHA = end_lsa_on_device;
	for (int i = 0; i < MAX_ARRIVAL_TIME_HISTOGRAM + 1; i++)
	{
		stats.Write_arrival_time.push_back(0);
		stats.Read_arrival_time.push_back(0);
	}
	for (int i = 0; i < MAX_REQSIZE_HISTOGRAM_ITEMS + 1; i++)
	{
		stats.Write_size_histogram.push_back(0);
		stats.Read_size_histogram.push_back(0);
	}
	stats.Total_generated_requests = 0;
	stats.Total_accessed_lbas = 0;

	std::ifstream trace_file_temp;
	trace_file_temp.open(trace_file_path, std::ios::in);
	if (!trace_file_temp.is_open())
	{
		PRINT_ERROR("Error while opening the input trace file!")
	}

	std::string trace_line;
	char *pEnd;
	sim_time_type last_request_arrival_time = 0;
	sim_time_type sum_inter_arrival = 0;
	uint64_t sum_request_size = 0;
	std::vector<std::string> line_splitted;
	while (std::getline(trace_file_temp, trace_line))
	{
		Utils::Helper_Functions::Remove_cr(trace_line);
		line_splitted.clear();
		Utils::Helper_Functions::Tokenize(trace_line, ASCIILineDelimiter, line_splitted);
		trim_trace_tokens(line_splitted);
		if (!ASCII_LINE_SIZE_OK(line_splitted.size()))
		{
			break;
		}
		if (line_splitted[ASCIITraceTypeColumn].compare(ASCIITraceTrimCode) == 0 || line_splitted[ASCIITraceTypeColumn].compare(ASCIITraceReserveCode) == 0)
		{
			continue;//management commands do not access data
		}
		sim_time_type prev_time = last_request_arrival_time;
		last_request_arrival_time = std::strtoull(line_splitted[ASCIITraceTimeColumn].c_str(), &pEnd, 10);
		if (last_request_arrival_time < prev_time)
		{
			PRINT_ERROR("Unexpected request arrival time: " << last_request_arrival_time << "\nMQSim expects request arrival times to be monotonic increasing in the input trace!")
		}
		sim_time_type diff = (last_request_arrival_time - prev_time) / 1000; //The arrival rate histogram is stored in the microsecond unit
		sum_inter_arrival += last_request_arrival_time - prev_time;

		unsigned int LBA_count = std::strtoul(line_splitted[ASCIITraceSizeColumn].c_str(), &pEnd, 0);
		sum_request_size += LBA_count;
		LHA_type start_LBA = std::strtoull(line_splitted[ASCIITraceAddressColumn].c_str(), &pEnd, 0);
		if (start_LBA <= (end_lsa_on_device - start_lsa_on_device))
		{
			start_LBA += start_lsa_on_device;
		}
		else
		{
			start_LBA = start_lsa_on_device + start_LBA % (end_lsa_on_device - start_lsa_on_device);
		}
		LHA_type end_LBA = start_LBA + LBA_count - 1;
		if (end_LBA > end_lsa_on_device)
		{
			end_LBA = start_lsa_on_device + (end_LBA - end_lsa_on_device) - 1;
		}

		//Address access pattern statistics
		while (start_LBA <= end_LBA)
		{
			LPA_type device_address = Convert_host_logical_address_to_device_address(start_LBA);
			page_status_type access_status_bitmap = Find_NVM_subunit_access_bitmap(start_LBA);
			if (line_splitted[ASCIITraceTypeColumn].compare(ASCIITraceWriteCode) == 0)
			{
				if (stats.Write_address_access_pattern.find(device_address) == stats.Write_address_access_pattern.end())
				{
					Utils::Address_Histogram_Unit hist;
					hist.Access_count = 1;
					hist.Accessed_sub_units = access_status_bitmap;
					stats.Write_address_access_pattern[device_address] = hist;
				}
				else
				{
					stats.Write_address_access_pattern[device_address].Access_count = stats.Write_address_access_pattern[device_address].Access_count + 1;
					stats.Write_address_access_pattern[device_address].Accessed_sub_units = stats.Write_address_access_pattern[device_address].Accessed_sub_units | access_status_bitmap;
				}

				if (stats.Read_address_access_pattern.find(device_address) != stats.Read_address_access_pattern.end())
				{
					stats.Write_read_shared_addresses.insert(device_address);
				}
			}
			else
			{
				if (stats.Read_address_access_pattern.find(device_address) == stats.Read_address_access_pattern.end())
				{
					Utils::Address_Histogram_Unit hist;
					hist.Access_count = 1;
					hist.Accessed_sub_units = access_status_bitmap;
					stats.Read_address_access_pattern[device_address] = hist;
				}
				else
				{
					stats.Read_address_access_pattern[device_address].Access_count = stats.Read_address_access_pattern[device_address].Access_count + 1;
					stats.Read_address_access_pattern[device_address].Accessed_sub_units = stats.Read_address_access_pattern[device_address].Accessed_sub_units | access_status_bitmap;
				}

				if (stats.Write_address_access_pattern.find(device_address) != stats.Write_address_access_pattern.end())
				{
					stats.Write_read_shared_addresses.insert(device_address);
				}
			}
			stats.Total_accessed_lbas++;
			start_LBA++;
			if (start_LBA > end_lsa_on_device)
			{
				start_LBA = start_lsa_on_device;
			}
		}

		//Request size statistics
		if (line_splitted[ASCIITraceTypeColumn].compare(ASCIITraceWriteCode) == 0)
		{
			if (diff < MAX_ARRIVAL_TIME_HISTOGRAM)
			{
				stats.Write_arrival_time[diff]++;
			}
			else
			{
				stats.Write_arrival_time[MAX_ARRIVAL_TIME_HISTOGRAM]++;
			}

			if (LBA_count < MAX_REQSIZE_HISTOGRAM_ITEMS)
			{
				stats.Write_size_histogram[LBA_count]++;
			}
			else
			{
				stats.Write_size_histogram[MAX_REQSIZE_HISTOGRAM_ITEMS]++;
			}
		}
		else
		{
			if (diff < MAX_ARRIVAL_TIME_HISTOGRAM)
			{
				stats.Read_arrival_time[diff]++;
			}
			else
			{
				stats.Read_arrival_time[MAX_ARRIVAL_TIME_HISTOGRAM]++;
			}

			if (LBA_count < MAX_REQSIZE_HISTOGRAM_ITEMS)
			{
				stats.Read_size_histogram[LBA_count]++;
			}
			else
			{
				stats.Read_size_histogram[(unsigned int)MAX_REQSIZE_HISTOGRAM_ITEMS]++;
			}
		}
		stats.Total_generated_requests++;
	}
	trace_file_temp.close();
	stats.Average_request_size_sector = (unsigned int)(sum_request_size / stats.Total_generated_requests);
	stats.Average_inter_arrival_time_nano_sec = sum_inter_arrival / stats.Total_generated_requests;

	stats.Initial_occupancy_ratio = initial_occupancy_ratio;
	stats.Replay_no = total_replay_no;
}
} // namespace Host_Components