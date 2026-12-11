#[cfg(windows)]
use anyhow::Context;
use anyhow::{bail, Result};
use std::{
    fs::File,
    io::{Read, Seek},
    process::{Child, Command, ExitStatus},
    time::{Duration, Instant},
};

#[cfg(unix)]
pub mod unix {
    use std::sync::atomic::{AtomicBool, Ordering};

    static INTERRUPTED: AtomicBool = AtomicBool::new(false);

    extern "C" fn interrupt(_: libc::c_int) {
        INTERRUPTED.store(true, Ordering::Relaxed);
    }

    pub fn install_interrupt_handler() -> std::io::Result<()> {
        let handler = interrupt as *const () as libc::sighandler_t;
        for signal in [libc::SIGINT, libc::SIGTERM] {
            if unsafe { libc::signal(signal, handler) } == libc::SIG_ERR {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(())
    }

    pub fn interrupted() -> bool {
        INTERRUPTED.load(Ordering::Relaxed)
    }
}

pub struct Running {
    pub label: String,
    pub started: Instant,
    child: Child,
    output: File,
    stopped: bool,
    #[cfg(windows)]
    _job: std::os::windows::io::OwnedHandle,
}

impl Running {
    pub fn spawn(label: String, mut command: Command) -> Result<Self> {
        let output = tempfile::tempfile()?;
        command.stdout(output.try_clone()?).stderr(output.try_clone()?);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let started = Instant::now();
        #[cfg(windows)]
        let (child, job) = windows::spawn(command)?;
        #[cfg(unix)]
        let child = command.spawn()?;
        Ok(Self {
            label,
            started,
            child,
            output,
            stopped: false,
            #[cfg(windows)]
            _job: job,
        })
    }

    pub fn poll(&mut self, limit: Duration) -> Result<Option<ExitStatus>> {
        let status = self.child.try_wait()?;
        // A successful exit first observed after the deadline may have happened late.
        if self.started.elapsed() >= limit {
            bail!("TIMEOUT after {}s", limit.as_secs_f64());
        }
        Ok(status)
    }

    pub fn stop(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(self._job.as_raw_handle(), 1);
            }
        }
        #[cfg(unix)]
        unsafe {
            libc::kill(-(self.child.id() as i32), libc::SIGKILL);
        }
        let _ = self.child.wait();
    }

    pub fn diagnostics(&mut self) -> Result<String> {
        self.output.rewind()?;
        let mut bytes = Vec::new();
        self.output.read_to_end(&mut bytes)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(windows)]
pub mod windows {
    use super::*;
    use std::{
        env,
        io::Write,
        mem::{size_of, zeroed},
        os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::Stdio,
        ptr::null,
    };
    use windows_sys::Win32::System::JobObjects::*;

    // The supervisor cannot start the test until the parent owns its complete job.
    pub fn spawn(command: Command) -> Result<(Child, OwnedHandle)> {
        let handle = unsafe { CreateJobObjectW(null(), null()) };
        if handle.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        let job = unsafe { OwnedHandle::from_raw_handle(handle) };
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        // Output handles on Command are opaque. The caller configures capture on the
        // supervisor command itself before calling this function.
        let mut command = command;
        let mut child = command.stdin(Stdio::piped()).spawn()?;
        if unsafe { AssignProcessToJobObject(handle, child.as_raw_handle()) } == 0 {
            let error = std::io::Error::last_os_error();
            let _ = child.kill();
            let _ = child.wait();
            return Err(error).context("assigning integration supervisor to its job");
        }
        child.stdin.take().context("missing supervisor stdin")?.write_all(&[1])?;
        Ok((child, job))
    }

    pub fn supervise() -> Result<i32> {
        std::io::stdin().read_exact(&mut [0])?;
        let mut args = env::args_os().skip(2);
        Ok(Command::new(args.next().context("missing case executable")?)
            .args(args)
            .stdin(Stdio::null())
            .status()?
            .code()
            .unwrap_or(1))
    }
}

pub fn case_command(program: &std::path::Path, _supervisor: &std::path::Path) -> Result<Command> {
    #[cfg(windows)]
    {
        let mut cmd = Command::new(_supervisor);
        cmd.arg("--supervise").arg(program);
        Ok(cmd)
    }
    #[cfg(unix)]
    {
        Ok(Command::new(program))
    }
}
