#include <fstream>
#include <algorithm>
#include <set>
#include "Atnv_Ext.h"
#include "NVM_Transaction_Flash.h"
#include "NVM_Transaction_Flash_WR.h"
#include "Address_Mapping_Unit_Page_Level.h"
#include "../sim/Engine.h"

namespace SSD_Components
{
	Atnv_FTL_Mode Atnv_Ext::FTL_Mode = Atnv_FTL_Mode::VANILLA;
	sim_time_type Atnv_Ext::FTL_Lookup_Latency = 0;
	sim_time_type Atnv_Ext::FTL_Update_Latency = 0;
	unsigned int Atnv_Ext::FTL_Core_Count = 4;
	bool Atnv_Ext::Mapping_Update_On_Critical_Path = true;
	bool Atnv_Ext::GC_Disabled = false;
	bool Atnv_Ext::Ideal_FTL_For_Migration = false;
	bool Atnv_Ext::Trim_Invalidates_Pages = true;
	void (*Atnv_Ext::Deferred_write_completion_handler)(const Atnv_Deferred_Write&) = NULL;
	void (*Atnv_Ext::Trim_done_handler)(uint64_t) = NULL;

	Address_Mapping_Unit_Page_Level* Atnv_Ext::amu = NULL;
	unsigned int Atnv_Ext::sectors_per_page = 32;
	unsigned int Atnv_Ext::entries_per_tp = 1;
	std::vector<sim_time_type> Atnv_Ext::ftl_core_free_time;
	std::unordered_map<uint64_t, Atnv_Ext::TP_State> Atnv_Ext::tp_states;
	std::unordered_set<uint64_t> Atnv_Ext::reserved_lpas;
	std::unordered_set<uint64_t> Atnv_Ext::tracked_lpas;
	std::vector<std::pair<std::string, std::vector<Atnv_Replay_Stat>*>> Atnv_Ext::replay_stats;

	uint64_t Atnv_Ext::STAT_user_reads = 0, Atnv_Ext::STAT_user_writes = 0, Atnv_Ext::STAT_mapping_reads = 0, Atnv_Ext::STAT_mapping_writes = 0;
	uint64_t Atnv_Ext::STAT_gc_reads = 0, Atnv_Ext::STAT_gc_writes = 0, Atnv_Ext::STAT_erases = 0;
	uint64_t Atnv_Ext::STAT_bypass_reads = 0, Atnv_Ext::STAT_translated_reads = 0, Atnv_Ext::STAT_preexec_writes = 0, Atnv_Ext::STAT_conventional_writes = 0;
	uint64_t Atnv_Ext::STAT_reserve_cmds = 0, Atnv_Ext::STAT_reserved_pages = 0, Atnv_Ext::STAT_reserve_tp_updates = 0;
	uint64_t Atnv_Ext::STAT_trim_cmds = 0, Atnv_Ext::STAT_trimmed_pages = 0, Atnv_Ext::STAT_tp_persist_requests = 0, Atnv_Ext::STAT_tp_persist_coalesced = 0;
	uint64_t Atnv_Ext::STAT_deferred_writes = 0, Atnv_Ext::STAT_tracked_gc_relocations = 0;
	uint64_t Atnv_Ext::STAT_sum_ftl_wait_ns = 0, Atnv_Ext::STAT_ftl_jobs = 0;
	uint64_t Atnv_Ext::STAT_migration_mapping_updates = 0, Atnv_Ext::STAT_onchip_mapping_updates = 0;
	std::string Atnv_Ext::DBG_text;
	long long Atnv_Ext::DBG_replay = -1, Atnv_Ext::DBG_cur_op = -1, Atnv_Ext::DBG_state = -1, Atnv_Ext::DBG_outstanding = 0, Atnv_Ext::DBG_host_waiting = 0, Atnv_Ext::DBG_inflight = 0;

	void Atnv_Ext::Reset()
	{
		tp_states.clear();
		reserved_lpas.clear();
		tracked_lpas.clear();
		ftl_core_free_time.assign(std::max(1u, FTL_Core_Count), 0);
		STAT_user_reads = STAT_user_writes = STAT_mapping_reads = STAT_mapping_writes = 0;
		STAT_gc_reads = STAT_gc_writes = STAT_erases = 0;
		STAT_bypass_reads = STAT_translated_reads = STAT_preexec_writes = STAT_conventional_writes = 0;
		STAT_reserve_cmds = STAT_reserved_pages = STAT_reserve_tp_updates = 0;
		STAT_trim_cmds = STAT_trimmed_pages = STAT_tp_persist_requests = STAT_tp_persist_coalesced = 0;
		STAT_deferred_writes = STAT_tracked_gc_relocations = 0;
		STAT_sum_ftl_wait_ns = STAT_ftl_jobs = 0;
		STAT_migration_mapping_updates = STAT_onchip_mapping_updates = 0;
	}

	void Atnv_Ext::Attach_mapping_unit(Address_Mapping_Unit_Page_Level* unit, unsigned int spp, unsigned int ept)
	{
		amu = unit;
		sectors_per_page = spp;
		entries_per_tp = std::max(1u, ept);
		Reset();
	}

	//------------------------------------------------------------------------------------------
	// FTL firmware processing model: FTL_Core_Count servers, each job is served by the earliest free core.
	//------------------------------------------------------------------------------------------
	sim_time_type Atnv_Ext::Occupy_ftl_cores(sim_time_type cost)
	{
		if (ftl_core_free_time.empty()) {
			ftl_core_free_time.assign(std::max(1u, FTL_Core_Count), 0);
		}
		auto core = std::min_element(ftl_core_free_time.begin(), ftl_core_free_time.end());
		sim_time_type start = std::max(Simulator->Time(), *core);
		*core = start + cost;
		STAT_ftl_jobs++;
		STAT_sum_ftl_wait_ns += (*core - Simulator->Time());
		return *core;
	}

	sim_time_type Atnv_Ext::Reserve_ftl_processing(const std::list<NVM_Transaction*>& transactions)
	{
		sim_time_type ready = Simulator->Time();
		if (!Active()) {
			return ready;
		}
		bool timed = (FTL_Mode == Atnv_FTL_Mode::CONVENTIONAL) && (FTL_Lookup_Latency > 0 || FTL_Update_Latency > 0);
		for (auto it = transactions.begin(); it != transactions.end(); it++) {
			NVM_Transaction_Flash* tr = (NVM_Transaction_Flash*)(*it);
			sim_time_type cost = 0;
			if (Free_ftl(tr->Atnv_flags)) {
				continue;
			}
			if (tr->Type == Transaction_Type::READ) {
				if (tr->Atnv_flags & ATNV_FLAG_READ_BYPASS) {
					STAT_bypass_reads++;
				} else {
					STAT_translated_reads++;
					cost = FTL_Lookup_Latency;
				}
			} else if (tr->Type == Transaction_Type::WRITE) {
				if (!Is_reserved(tr->Stream_id, tr->LPA)) {
					cost = FTL_Lookup_Latency + FTL_Update_Latency;
				}
			}
			if (timed && cost > 0) {
				sim_time_type done = Occupy_ftl_cores(cost);
				if (done > ready) {
					ready = done;
				}
			}
		}
		return ready;
	}

	//------------------------------------------------------------------------------------------
	// Mapping persistence
	//------------------------------------------------------------------------------------------
	void Atnv_Ext::issue_tp_write(stream_id_type stream_id, uint32_t mvpn, TP_State& st)
	{
		st.In_flight = true;
		st.Issued_gen++;
		if (!amu->Atnv_issue_tp_write(stream_id, mvpn)) {
			//The translation page is being relocated by GC, which rewrites it anyway: consider it persisted
			On_tp_write_done(stream_id, mvpn);
		}
	}

	uint64_t Atnv_Ext::Persist(stream_id_type stream_id, LPA_type lpa)
	{
		if (!Persist_enabled()) {
			return 0;
		}
		uint32_t mvpn = (uint32_t)(lpa / entries_per_tp);
		STAT_tp_persist_requests++;
		TP_State& st = tp_states[key(stream_id, mvpn)];
		if (!st.In_flight) {
			issue_tp_write(stream_id, mvpn, st);
			return tp_states[key(stream_id, mvpn)].Issued_gen;
		}
		st.Dirty_again = true;
		STAT_tp_persist_coalesced++;
		return st.Issued_gen + 1;
	}

	void Atnv_Ext::On_tp_write_done(stream_id_type stream_id, uint32_t mvpn)
	{
		auto it = tp_states.find(key(stream_id, mvpn));
		if (it == tp_states.end()) {
			return;//TP write not issued by this module (e.g., vanilla CMT eviction)
		}
		TP_State& st = it->second;
		st.In_flight = false;
		st.Completed_gen = st.Issued_gen;
		std::vector<Atnv_Deferred_Write> released;
		for (auto w = st.Waiters.begin(); w != st.Waiters.end(); ) {
			if (w->Needed_gen <= st.Completed_gen) {
				released.push_back(*w);
				st.Waiters.erase(w++);
			} else {
				w++;
			}
		}
		std::vector<uint64_t> trim_tokens;
		for (auto w = st.Trim_waiters.begin(); w != st.Trim_waiters.end(); ) {
			if (w->first <= st.Completed_gen) {
				trim_tokens.push_back(w->second);
				st.Trim_waiters.erase(w++);
			} else {
				w++;
			}
		}
		if (st.Dirty_again) {
			st.Dirty_again = false;
			issue_tp_write(stream_id, mvpn, st);
		}
		if (Deferred_write_completion_handler != NULL) {
			for (auto& w : released) {
				Deferred_write_completion_handler(w);
			}
		}
		if (Trim_done_handler != NULL) {
			for (auto token : trim_tokens) {
				Trim_done_handler(token);
			}
		}
	}

	bool Atnv_Ext::Defer_write_completion(NVM_Transaction_Flash* tr)
	{
		if (!Persist_enabled() || !Mapping_Update_On_Critical_Path) {
			return false;
		}
		if (tr->Type != Transaction_Type::WRITE || (tr->Source != Transaction_Source_Type::USERIO && tr->Source != Transaction_Source_Type::CACHE)) {
			return false;
		}
		if (tr->Atnv_persist_gen == 0) {
			return false;
		}
		uint32_t mvpn = (uint32_t)(tr->LPA / entries_per_tp);
		auto it = tp_states.find(key(tr->Stream_id, mvpn));
		if (it == tp_states.end() || it->second.Completed_gen >= tr->Atnv_persist_gen) {
			return false;
		}
		Atnv_Deferred_Write w;
		w.Stream_id = tr->Stream_id;
		w.LPA = tr->LPA;
		w.Size_in_byte = tr->Data_and_metadata_size_in_byte;
		w.DataTimeStamp = ((NVM_Transaction_Flash_WR*)tr)->DataTimeStamp;
		w.Needed_gen = tr->Atnv_persist_gen;
		it->second.Waiters.push_back(w);
		STAT_deferred_writes++;
		return true;
	}

	void Atnv_Ext::On_user_write_mapped(NVM_Transaction_Flash_WR* tr)
	{
		tr->Atnv_persist_gen = 0;
		if (!Active()) {
			return;
		}
		uint64_t k = key(tr->Stream_id, tr->LPA);
		if (reserved_lpas.erase(k) > 0) {
			//Mapping was pre-executed by a reservation command: no mapping update on the critical path
			STAT_preexec_writes++;
			tracked_lpas.insert(k);
			return;
		}
		STAT_conventional_writes++;
		if (tr->Atnv_flags & ATNV_FLAG_MIGRATION) STAT_migration_mapping_updates++; else STAT_onchip_mapping_updates++;
		if (Free_ftl(tr->Atnv_flags)) {
			return;//ideal FTL for inter-tier migration: no mapping update cost
		}
		tr->Atnv_persist_gen = Persist(tr->Stream_id, tr->LPA);
	}

	void Atnv_Ext::On_gc_write_mapped(stream_id_type stream_id, LPA_type lpa)
	{
		if (!Active()) {
			return;
		}
		if (tracked_lpas.find(key(stream_id, lpa)) != tracked_lpas.end()) {
			STAT_tracked_gc_relocations++;//requires host PPN synchronization (CFB handler)
		}
		Persist(stream_id, lpa);
	}

	//------------------------------------------------------------------------------------------
	// Management commands
	//------------------------------------------------------------------------------------------
	bool Atnv_Ext::Is_reserved(stream_id_type stream_id, LPA_type lpa)
	{
		return reserved_lpas.find(key(stream_id, lpa)) != reserved_lpas.end();
	}

	void Atnv_Ext::Handle_reserve(stream_id_type stream_id, LPA_type start_lpa, LPA_type page_count)
	{
		if (!Active()) {
			return;
		}
		STAT_reserve_cmds++;
		std::set<uint32_t> mvpns;
		for (LPA_type lpa = start_lpa; lpa < start_lpa + page_count; lpa++) {
			if (reserved_lpas.insert(key(stream_id, lpa)).second) {
				STAT_reserved_pages++;
				mvpns.insert((uint32_t)(lpa / entries_per_tp));
			}
		}
		for (auto mvpn : mvpns) {
			STAT_reserve_tp_updates++;
			if (FTL_Mode == Atnv_FTL_Mode::CONVENTIONAL && FTL_Update_Latency > 0) {
				Occupy_ftl_cores(FTL_Update_Latency);//one range update per translation page
			}
			Persist(stream_id, (LPA_type)mvpn * entries_per_tp);
		}
	}

	unsigned int Atnv_Ext::Handle_trim(stream_id_type stream_id, LPA_type start_lpa, LPA_type page_count, bool deferred, bool blocking, uint64_t token)
	{
		if (!Active()) {
			return 0;
		}
		STAT_trim_cmds++;
		std::set<uint32_t> mvpns;
		for (LPA_type lpa = start_lpa; lpa < start_lpa + page_count; lpa++) {
			if (!Trim_Invalidates_Pages || amu->Atnv_trim(stream_id, lpa)) {
				STAT_trimmed_pages++;
				STAT_migration_mapping_updates++;
				tracked_lpas.erase(key(stream_id, lpa));
				if (!deferred) {
					mvpns.insert((uint32_t)(lpa / entries_per_tp));
				}
			}
		}
		unsigned int pending = 0;
		for (auto mvpn : mvpns) {
			if (FTL_Mode == Atnv_FTL_Mode::CONVENTIONAL && FTL_Update_Latency > 0) {
				Occupy_ftl_cores(FTL_Update_Latency);
			}
			uint64_t gen = Persist(stream_id, (LPA_type)mvpn * entries_per_tp);
			if (blocking && gen > 0 && Mapping_Update_On_Critical_Path && Trim_done_handler != NULL) {
				TP_State& st = tp_states[key(stream_id, mvpn)];
				if (st.Completed_gen < gen) {
					st.Trim_waiters.push_back(std::make_pair(gen, token));
					pending++;
				}
			}
		}
		return pending;
	}

	//------------------------------------------------------------------------------------------
	// Statistics
	//------------------------------------------------------------------------------------------
	void Atnv_Ext::Count_serviced_transaction(NVM_Transaction_Flash* tr)
	{
		if (tr->Type == Transaction_Type::ERASE) {
			STAT_erases++;
			return;
		}
		bool rd = (tr->Type == Transaction_Type::READ);
		switch (tr->Source) {
			case Transaction_Source_Type::USERIO:
			case Transaction_Source_Type::CACHE:
				if (rd) STAT_user_reads++; else STAT_user_writes++;
				break;
			case Transaction_Source_Type::MAPPING:
				if (rd) STAT_mapping_reads++; else STAT_mapping_writes++;
				break;
			case Transaction_Source_Type::GC_WL:
				if (rd) STAT_gc_reads++; else STAT_gc_writes++;
				break;
		}
	}

	void Atnv_Ext::Register_replay_stats(const std::string& output_path, std::vector<Atnv_Replay_Stat>* stats)
	{
		replay_stats.push_back(std::make_pair(output_path, stats));
	}

	void Atnv_Ext::Write_outputs()
	{
		for (auto& rs : replay_stats) {
			std::ofstream f(rs.first + ".replay.csv");
			f << "replay,first_arrival_ns,last_arrival_ns,last_completion_ns,read_requests,write_requests,mgmt_requests,read_bytes,write_bytes,"
				<< "sum_read_device_ns,sum_write_device_ns,sum_read_delay_ns,sum_write_delay_ns,"
				<< "first_read_arrival_ns,last_read_completion_ns,first_write_arrival_ns,last_write_completion_ns\n";
			for (size_t i = 0; i < rs.second->size(); i++) {
				Atnv_Replay_Stat& s = (*rs.second)[i];
				auto t = [](sim_time_type v) { return v == INVALID_TIME ? std::string("-1") : std::to_string(v); };
				f << i << "," << t(s.First_arrival) << "," << s.Last_arrival << "," << s.Last_completion << ","
					<< s.Read_requests << "," << s.Write_requests << "," << s.Mgmt_requests << "," << s.Read_bytes << "," << s.Write_bytes << ","
					<< s.Sum_read_device_time << "," << s.Sum_write_device_time << "," << s.Sum_read_delay << "," << s.Sum_write_delay << ","
					<< t(s.First_read_arrival) << "," << s.Last_read_completion << "," << t(s.First_write_arrival) << "," << s.Last_write_completion << "\n";
			}
			f.close();
			bool has_ops = false;
			for (auto& s : *rs.second) { if (s.Op_end.size() > 0) { has_ops = true; break; } }
			if (has_ops) {
				std::ofstream fw(rs.first + ".window.csv");
				fw << "replay,window_start_ns,window_end_ns,ops\n";
				std::ofstream fo(rs.first + ".optime.csv");
				fo << "replay,op,start_ns,stall_ns,end_ns\n";
				for (size_t i = 0; i < rs.second->size(); i++) {
					Atnv_Replay_Stat& s = (*rs.second)[i];
					if (s.Op_end.size() == 0) continue;
					fw << i << "," << s.Window_start << "," << s.Window_end << "," << s.Op_end.size() << "\n";
					for (size_t k = 0; k < s.Op_end.size(); k++) {
						fo << i << "," << k << "," << (s.Op_start[k] - s.Window_start) << "," << s.Op_stall[k] << "," << (s.Op_end[k] - s.Window_start) << "\n";
					}
				}
			}
		}
		if (replay_stats.size() > 0) {
			std::ofstream f(replay_stats[0].first + ".ftl.json");
			const char* mode = FTL_Mode == Atnv_FTL_Mode::VANILLA ? "VANILLA" : (FTL_Mode == Atnv_FTL_Mode::IDEAL ? "IDEAL" : "CONVENTIONAL");
			f << "{\n"
				<< "  \"ftl_mode\": \"" << mode << "\",\n"
				<< "  \"entries_per_translation_page\": " << entries_per_tp << ",\n"
				<< "  \"flash_user_reads\": " << STAT_user_reads << ",\n"
				<< "  \"flash_user_writes\": " << STAT_user_writes << ",\n"
				<< "  \"flash_mapping_reads\": " << STAT_mapping_reads << ",\n"
				<< "  \"flash_mapping_writes\": " << STAT_mapping_writes << ",\n"
				<< "  \"flash_gc_reads\": " << STAT_gc_reads << ",\n"
				<< "  \"flash_gc_writes\": " << STAT_gc_writes << ",\n"
				<< "  \"flash_erases\": " << STAT_erases << ",\n"
				<< "  \"bypass_reads\": " << STAT_bypass_reads << ",\n"
				<< "  \"translated_reads\": " << STAT_translated_reads << ",\n"
				<< "  \"preexec_writes\": " << STAT_preexec_writes << ",\n"
				<< "  \"conventional_writes\": " << STAT_conventional_writes << ",\n"
				<< "  \"reserve_cmds\": " << STAT_reserve_cmds << ",\n"
				<< "  \"reserved_pages\": " << STAT_reserved_pages << ",\n"
				<< "  \"reserve_tp_updates\": " << STAT_reserve_tp_updates << ",\n"
				<< "  \"trim_cmds\": " << STAT_trim_cmds << ",\n"
				<< "  \"trimmed_pages\": " << STAT_trimmed_pages << ",\n"
				<< "  \"tp_persist_requests\": " << STAT_tp_persist_requests << ",\n"
				<< "  \"tp_persist_coalesced\": " << STAT_tp_persist_coalesced << ",\n"
				<< "  \"deferred_writes\": " << STAT_deferred_writes << ",\n"
				<< "  \"tracked_gc_relocations\": " << STAT_tracked_gc_relocations << ",\n"
				<< "  \"ftl_jobs\": " << STAT_ftl_jobs << ",\n"
				<< "  \"sum_ftl_wait_ns\": " << STAT_sum_ftl_wait_ns << ",\n"
				<< "  \"migration_mapping_updates\": " << STAT_migration_mapping_updates << ",\n"
				<< "  \"onchip_mapping_updates\": " << STAT_onchip_mapping_updates << ",\n"
				<< "  \"host_final_state\": {\"replay\": " << DBG_replay << ", \"op\": " << DBG_cur_op << ", \"state\": " << DBG_state
				<< ", \"outstanding_for_op\": " << DBG_outstanding << ", \"host_queue\": " << DBG_host_waiting << ", \"in_flight\": " << DBG_inflight << ", \"requests\": \"" << DBG_text << "\", \"mapping_unit\": \"" << (amu != NULL ? amu->Atnv_debug_state() : std::string()) << "\"}\n"
				<< "}\n";
			f.close();
		}
		replay_stats.clear();
	}
}
