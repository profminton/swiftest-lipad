! Copyright 2026 - The Minton Group at Purdue University
! This file is part of Swiftest.
! Swiftest is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
! as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
! Swiftest is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty
! of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
! You should have received a copy of the GNU General Public License along with Swiftest.
! If not, see: https://www.gnu.org/licenses.

submodule(lipad) s_lipad_io
   !! author: David A. Minton
   !!
   !! The output of the LIPAD add-on, written through the add-on output hooks of Swiftest: lipad_state.arrows, the
   !! evolving run state that LIPAD keeps among its LIPAD_* keys (the key of the random number generator, the next entry
   !! of the generation file, the dust reservoir and others, see lipad_restart_key). Each frame has one row per key, with
   !! the frame's frame_id and time, the key and its value as text, so that a restart from any frame picks up the state of
   !! that frame. The frame_id column lets the default swiftest_addon%prepare_restart_output cut the stream back on a
   !! restart. Output from before this stream existed kept the state in param.restart.in, which such a run restarts from.
   use arrow_io
   use swiftest_arrow_store, only: swiftest_arrow_join_path, swiftest_arrow_init_empty_stream, &
                                   swiftest_arrow_find_time_row, swiftest_arrow_time_tol
   implicit none

   character(len=*), parameter :: LIPAD_STATE_STREAM = "lipad_state.arrows"
      !! File name of the LIPAD state stream in the output directory

contains

   module function lipad_io_output_streams(self) result(names)
      !! author: David A. Minton
      !!
      !! The stream LIPAD writes in the output directory.
      implicit none
      ! Arguments
      class(lipad_addon), intent(in) :: self
         !! LIPAD add-on
      ! Result
      character(len=STRMAX), dimension(:), allocatable :: names
         !! File names of the streams

      allocate(names(1))
      names(1) = LIPAD_STATE_STREAM

      return
   end function lipad_io_output_streams


   module subroutine lipad_io_initialize_output(self, nbody_system, param)
      !! author: David A. Minton
      !!
      !! Creates the empty state stream when a new run starts.
      implicit none
      ! Arguments
      class(lipad_addon),           target, intent(inout) :: self
         !! LIPAD add-on
      class(swiftest_nbody_system), target, intent(inout) :: nbody_system
         !! Swiftest nbody system object
      class(swiftest_parameters),           intent(inout) :: param
         !! Current run configuration parameters
      ! Internals
      type(arrow_schema) :: schema

#ifdef COARRAY
      if (param%lcoarray .and. this_image() /= 1) return
#endif
      call build_state_schema(schema)
      call swiftest_arrow_init_empty_stream(swiftest_arrow_join_path(trim(adjustl(param%outfile)), LIPAD_STATE_STREAM), &
                                            schema, "init " // LIPAD_STATE_STREAM)

      return
   end subroutine lipad_io_initialize_output


   module subroutine lipad_io_dump_output(self, system_history, islot, nframes, frame_id0, frame_values, param)
      !! author: David A. Minton
      !!
      !! Writes the state keys that each buffered frame's copy of the add-on took in lipad_addon_prepare_snapshot, one row
      !! per key, as one batch. LIPAD adds no columns to frames.arrows.
      implicit none
      ! Arguments
      class(lipad_addon),                     intent(inout) :: self
         !! LIPAD add-on on the live system
      class(swiftest_storage),        target, intent(inout) :: system_history
         !! The buffered frames
      integer(I4B),                           intent(in)    :: islot
         !! The add-on's slot in each snapshot's list of add-ons
      integer(I4B),                           intent(in)    :: nframes
         !! Number of buffered frames to write
      integer(I8B),                           intent(in)    :: frame_id0
         !! frame_id of the first of them
      integer(I8B), dimension(:,:),           intent(out)   :: frame_values
         !! Values of the add-on's frames.arrows columns (it has none)
      class(swiftest_parameters),             intent(inout) :: param
         !! Current run configuration parameters
      ! Internals
      type(arrow_schema) :: schema
      type(arrow_writer) :: writer
      class(lipad_addon), pointer :: snap
      character(len=:), allocatable :: rpath
      integer(I4B) :: iframe, nkeys, kfirst, klast
      logical :: lexists
      integer(I8B), dimension(:), allocatable :: key_frame
      real(DP), dimension(:), allocatable :: key_time
      character(len=STRMAX), dimension(:), allocatable :: keys, vals

      frame_values(:,:) = 0_I8B
      nkeys = 0
      do iframe = 1, nframes
         snap => snapshot_addon(system_history, iframe, islot)
         if (.not. associated(snap)) cycle
         if (allocated(snap%restart_keys)) nkeys = nkeys + size(snap%restart_keys)
      end do
      if (nkeys == 0) return

      allocate(key_frame(nkeys), key_time(nkeys), keys(nkeys), vals(nkeys))
      klast = 0
      do iframe = 1, nframes
         snap => snapshot_addon(system_history, iframe, islot)
         if (.not. associated(snap)) cycle
         if (.not. allocated(snap%restart_keys)) cycle
         kfirst = klast + 1
         klast = klast + size(snap%restart_keys)
         key_frame(kfirst:klast) = frame_id0 + int(iframe - 1, I8B)
         select type(frame => system_history%frame(iframe)%item)
         class is (swiftest_nbody_system)
            key_time(kfirst:klast) = frame%t
         end select
         keys(kfirst:klast) = snap%restart_keys(:)
         vals(kfirst:klast) = snap%restart_values(:)
      end do

      rpath = swiftest_arrow_join_path(trim(adjustl(param%outfile)), LIPAD_STATE_STREAM)
      inquire(file=rpath, exist=lexists)
      call build_state_schema(schema)
      call writer%open(rpath, schema, lappend=lexists, call_identifier="dump " // LIPAD_STATE_STREAM)
      call writer%begin_batch(int(nkeys, I8B), "dump " // LIPAD_STATE_STREAM)
      call writer%set_col(1, key_frame, "dump " // LIPAD_STATE_STREAM)
      call writer%set_col(2, key_time, "dump " // LIPAD_STATE_STREAM)
      call writer%set_col(3, keys, "dump " // LIPAD_STATE_STREAM)
      call writer%set_col(4, vals, "dump " // LIPAD_STATE_STREAM)
      call writer%write_batch("dump " // LIPAD_STATE_STREAM)
      call writer%close("dump " // LIPAD_STATE_STREAM)

      return
   end subroutine lipad_io_dump_output


   module subroutine lipad_io_read_state(param, keys, vals)
      !! author: David A. Minton
      !!
      !! The state keys of the frame a restart starts from (at param%tstart), read from the state stream of the dataset
      !! in param%nc_in before the restart cuts the output back. Nothing is returned if the dataset has no such stream or
      !! no rows at that time.
      implicit none
      ! Arguments
      class(swiftest_parameters),                          intent(in)  :: param
         !! Current run configuration parameters
      character(len=STRMAX), dimension(:), allocatable,    intent(out) :: keys, vals
         !! The keys and their values
      ! Internals
      type(arrow_reader) :: reader
      character(len=:), allocatable :: path
      integer(I8B) :: nb, nr, b, r
      integer(I4B) :: nc
      real(DP) :: t
      real(DP), dimension(:), allocatable :: times
      character(len=STRMAX), dimension(:), allocatable :: names, values
      logical :: lfound

      path = swiftest_arrow_join_path(trim(adjustl(param%nc_in)), LIPAD_STATE_STREAM)
      inquire(file=path, exist=lfound)
      if (.not. lfound) return
      call reader%open(path, nb, nc, "read " // LIPAD_STATE_STREAM)
      call swiftest_arrow_find_time_row(reader, param%tstart, param%dt, b, r, t, .true., lfound)
      if (lfound) then
         if (abs(t - param%tstart) <= swiftest_arrow_time_tol(param%tstart, param%dt)) then
            call reader%read_batch(b, nr, "read " // LIPAD_STATE_STREAM)
            allocate(times(nr), names(nr), values(nr))
            call reader%get_col("time", times, "read " // LIPAD_STATE_STREAM)
            call reader%get_col("key", names, "read " // LIPAD_STATE_STREAM)
            call reader%get_col("value", values, "read " // LIPAD_STATE_STREAM)
            keys = pack(names, times == times(r))
            vals = pack(values, times == times(r))
         end if
      end if
      call reader%close()

      return
   end subroutine lipad_io_read_state


   subroutine build_state_schema(schema)
      !! author: David A. Minton
      !!
      !! Schema of the state stream: a frame's frame_id and time, a key, and its value as text. A frame may have a
      !! different number of keys from its neighbours.
      implicit none
      type(arrow_schema), intent(inout) :: schema
         !! Schema to build

      call schema%init(4_I4B, "build_state_schema")
      call schema%set_col(1, "frame_id", ARROW_INT64)
      call schema%set_col(2, "time", ARROW_FLOAT64)
      call schema%set_col(3, "key", ARROW_UTF8)
      call schema%set_col(4, "value", ARROW_UTF8)

      return
   end subroutine build_state_schema


   function snapshot_addon(system_history, iframe, islot) result(la)
      !! author: David A. Minton
      !!
      !! The LIPAD add-on in slot islot of buffered frame iframe, or null if that slot holds another add-on.
      implicit none
      class(swiftest_storage), target, intent(in) :: system_history
         !! The buffered frames
      integer(I4B),                    intent(in) :: iframe, islot
         !! Frame and add-on slot
      class(lipad_addon), pointer :: la
         !! The add-on

      la => null()
      if (.not. allocated(system_history%frame(iframe)%item)) return
      select type(snap => system_history%frame(iframe)%item)
      class is (swiftest_nbody_system)
         if (allocated(snap%addons)) then
            if (islot <= size(snap%addons)) then
               select type(addon => snap%addons(islot)%item)
               class is (lipad_addon)
                  la => addon
               end select
            end if
         end if
      end select

      return
   end function snapshot_addon

end submodule s_lipad_io
